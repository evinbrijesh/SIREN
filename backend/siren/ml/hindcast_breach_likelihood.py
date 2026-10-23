"""Breach-likelihood hindcast — SIREN v2.0 (spec §5.3), the one validation.

Composes the two calibrated judgment models OUT-OF-FOLD over the existing
887-window corpus (230 dated GLOF events + 401 stable-lake + 256
within-lake negatives, same source as the Tier-2 gate) and evaluates the
composed score against each tier alone:

    A-only   susceptibility OOF          (lake-level, spatial blocks)
    B-only   dynamic escalation OOF      (window-level, GroupKFold blocks)
    A × B    odds-update composition     (spec §3.2, frozen for this run)
    A×B+SAR  + evidence bonus            (only where SAR evidence exists —
                                          historical windows have none;
                                          coverage reported honestly)

Out-of-fold protocol (spec §10.2 — re-derive, don't persist):

* p_dynamic: ``train_dynamic_escalation._oof_probs`` (GroupKFold over the
  corpus's spatial blocks, seed 42) + the deployed Platt sidecar. Caveat
  recorded: the sidecar's Platt was fitted on these same OOF scores.
* p_static: the susceptibility training protocol re-run with OOF capture
  — GroupKFold over the susceptibility dataset's spatial blocks, each
  fold's booster + cross-fitted isotonic (identical config to
  ``train_spatial_block_cv``) scores (a) its held-out dataset rows and
  (b) every corpus window assigned to that block by the same spherical
  KMeans fit. The corpus carries the 4 static features per window, so no
  lake matching is needed and stable lakes (absent from the
  susceptibility training sample) are scored honestly out-of-fold.

Deliverables (one report, ``breach_likelihood_hindcast.json``):
    1. declared operating point — threshold at the 95th percentile of
       the negative OOF composed scores (~5% watchlist rate by
       construction, spec §10) with its (recall, FAR);
    2. ablation table (A / B / A×B / A×B+SAR) on identical windows;
    3. Brier + AUC per variant, plus a post-2015 temporal subset view;
    4. per-event misses table at the operating point, with the HMAGLOFDB
       driver/mechanism joined (landslide-triggered events are expected
       misses — counted explicitly).

Usage:
    python -m siren.ml.hindcast_breach_likelihood
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from siren.ml import train_susceptibility_spatial as sus

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS_PARQUET = (
    REPO_ROOT / "data" / "datasets" / "dynamic_escalation_train.parquet"
)
REPORT_PATH = (
    REPO_ROOT / "models" / "checkpoints"
    / "breach_likelihood_hindcast.json"
)
ESCALATION_MODEL = (
    REPO_ROOT / "models" / "checkpoints" / "xgboost_dynamic_escalation.json"
)
TEMPORAL_CUTOFF = pd.Timestamp("2015-01-01")  # Tier-2 gate's temporal view
WATCHLIST_RATE = 0.05  # operating point: 95th pct of negative OOF scores
STATIC_FEATURES = [
    "lake_elev_m", "log_lake_area_km2", "log_dist_glacier_m",
    "log_glacier_area_10km",
]


# --------------------------------------------------------------------------- #
# Out-of-fold p_static (susceptibility protocol + corpus scoring)
# --------------------------------------------------------------------------- #
def _susceptibility_oof_with_corpus(
    corpus: pd.DataFrame,
    n_nonbreach: int = 2000,
    n_blocks: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """OOF p_static for corpus windows via the susceptibility CV loop.

    Re-runs the ``train_spatial_block_cv`` protocol (same dataset, folds,
    booster config, cross-fitted isotonic) while additionally scoring the
    corpus windows with the fold holding out their block. Returns
    (oof_calibrated_per_corpus_window, diagnostics).
    """
    import xgboost as xgb
    from sklearn.isotonic import IsotonicRegression
    from sklearn.model_selection import GroupKFold

    ds, features = sus.load_leakage_free_dataset(
        n_nonbreach=n_nonbreach, n_blocks=n_blocks, seed=seed
    )
    X = ds[features].values.astype(np.float32)
    y = ds["breached"].values.astype(int)
    groups = ds["block"].values

    # Corpus windows -> blocks by the SAME kmeans fit the dataset used
    # (fit on the breach-lake geography — unsupervised, coordinate-only,
    # deterministic). The refit is asserted identical to the dataset's
    # block column so any drift fails loudly instead of silently
    # reshuffling the folds.
    pos = ds[ds["breached"] == 1]
    kmeans = sus._fit_blocks(
        pos["lat"].values, pos["lon"].values, n_blocks, seed
    )
    refit_blocks = kmeans.predict(
        sus._to_cartesian(ds["lat"].values, ds["lon"].values)
    )
    if not np.array_equal(refit_blocks, ds["block"].values):
        raise RuntimeError(
            "susceptibility block refit drifted from the training "
            "assignment — the OOF protocol is not reproducible"
        )
    corpus_blocks = kmeans.predict(
        sus._to_cartesian(corpus["lat"].values, corpus["lon"].values)
    )

    corpus_X = corpus[STATIC_FEATURES].values.astype(np.float32)
    oof_cal = np.full(len(corpus), np.nan)
    fold_diag: list[dict] = []
    for fold, (tr, te) in enumerate(
        GroupKFold(n_splits=n_blocks).split(X, y, groups)
    ):
        y_tr = y[tr]
        if len(np.unique(y_tr)) < 2:
            continue
        sp = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        model = xgb.XGBClassifier(
            **{**sus.XGBOOST_PARAMS, "random_state": seed + fold},
            scale_pos_weight=sp,
        )
        model.fit(X[tr], y_tr)

        # Corpus rows whose block this fold holds out — scored OOF.
        held_blocks = list(np.unique(groups[te]))
        cb = np.where(np.isin(corpus_blocks, held_blocks))[0]
        p_corpus = (
            model.predict_proba(corpus_X[cb])[:, 1] if len(cb) else None
        )

        # Cross-fitted isotonic — identical to train_spatial_block_cv.
        cal = None
        inner = list(GroupKFold(n_splits=2).split(X[tr], y_tr, groups[tr]))
        if inner:
            a_idx, b_idx = inner[0]
            tr_a, tr_b = tr[a_idx], tr[b_idx]
            if len(np.unique(y[tr_a])) == 2 and len(np.unique(y[tr_b])) == 2:
                sp_a = (y[tr_a] == 0).sum() / max((y[tr_a] == 1).sum(), 1)
                mdl_a = xgb.XGBClassifier(
                    **{**sus.XGBOOST_PARAMS, "random_state": seed + fold},
                    scale_pos_weight=sp_a,
                )
                mdl_a.fit(X[tr_a], y[tr_a])
                p_b = mdl_a.predict_proba(X[tr_b])[:, 1]
                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(p_b, y[tr_b])
                cal = iso

        if p_corpus is not None:
            oof_cal[cb] = (
                cal.predict(p_corpus) if cal is not None else p_corpus
            )
        fold_diag.append({
            "fold": fold,
            "heldout_blocks": [int(b) for b in held_blocks],
            "n_corpus_windows_scored": int(len(cb)),
            "cross_fitted_isotonic": cal is not None,
        })

    n_scored = int(np.isfinite(oof_cal).sum())
    logger.info(
        "p_static OOF: %d/%d corpus windows scored", n_scored, len(corpus)
    )
    return oof_cal, {
        "protocol": (
            "susceptibility grouped-CV re-run with OOF capture — corpus "
            "windows scored by the fold holding out their spatial block; "
            "cross-fitted isotonic identical to train_spatial_block_cv"
        ),
        "n_dataset_rows": int(len(ds)),
        "n_dataset_breached": int(y.sum()),
        "folds": fold_diag,
        "n_corpus_scored": n_scored,
    }


# --------------------------------------------------------------------------- #
# Out-of-fold p_dynamic (Tier-2 protocol + deployed Platt sidecar)
# --------------------------------------------------------------------------- #
def _dynamic_oof(corpus: pd.DataFrame, seed: int = 42) -> tuple[
    np.ndarray, np.ndarray, float, dict,
]:
    """OOF p_dynamic: GroupKFold raw scores + the deployed Platt sidecar."""
    from siren.ml.dataset_dynamic_escalation import FEATURE_NAMES
    from siren.ml.train_dynamic_escalation import _oof_probs

    X = corpus[FEATURE_NAMES].values.astype(np.float32)
    y = corpus["breached"].values.astype(int)
    oof_raw = _oof_probs(X, y, corpus["block"].values, 5, seed)

    cal_path = ESCALATION_MODEL.with_suffix(".calibration.json")
    cal = json.loads(cal_path.read_text())
    coef, intercept = (
        float(cal["platt"]["coef"]), float(cal["platt"]["intercept"])
    )
    p_cal = 1.0 / (1.0 + np.exp(-(coef * oof_raw + intercept)))
    p_cal = np.where(np.isnan(oof_raw), np.nan, p_cal)
    return oof_raw, p_cal, float(cal["base_rate"]), {
        "protocol": (
            "train_dynamic_escalation._oof_probs (GroupKFold over the "
            "corpus's spatial blocks, seed 42) + the deployed Platt "
            "sidecar"
        ),
        "caveat": (
            "the sidecar's Platt was fitted on these same OOF scores — "
            "the calibrator is in-sample; the booster never saw the "
            "window (that is the out-of-fold claim)"
        ),
        "n_scored": int(np.isfinite(oof_raw).sum()),
    }


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """ROC-AUC / PR-AUC / Brier on the rows where p is finite."""
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        roc_auc_score,
    )

    m = np.isfinite(p)
    y, p = y[m], p[m]
    if len(np.unique(y)) < 2:
        return {"n": int(m.sum()), "roc_auc": None, "pr_auc": None,
                "brier": None}
    return {
        "n": int(m.sum()),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
    }


def _recall_far(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    m = np.isfinite(p)
    y, p = y[m], p[m]
    flagged = p >= threshold
    tp = int((flagged & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    tn = int((~flagged & (y == 0)).sum())
    return {
        "threshold": round(float(threshold), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "far": round(fp / max(fp + tn, 1), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


# --------------------------------------------------------------------------- #
# HMAGLOFDB driver join for the misses table
# --------------------------------------------------------------------------- #
def _event_context() -> pd.DataFrame:
    """The corpus's pos rows re-derived with driver/mechanism fields.

    ``pos_i`` indexes the frame AFTER the corpus builder's elevation
    filter (``build_dataset`` drops rows without measured elevation and
    resets the index) — the join replicates that exact chain so
    ``pos_i`` addresses the same row it labelled in the corpus.
    """
    from siren.ml.dataset_dynamic_escalation import _load_dated_events

    ev = _load_dated_events()
    icimod = sus._load_icimod()
    ev = sus._match_icimod(ev, icimod)
    ev["lake_elev_m"] = ev["icimod_elev_m"].fillna(ev["Elev_lake"])
    ev = ev[ev["lake_elev_m"].notna()].reset_index(drop=True)
    keep = [
        "lat", "lon", "event_date", "Lake_name", "Driver_lake",
        "Driver_GLOF", "Mechanism",
    ]
    cols = [c for c in keep if c in ev.columns]
    return ev[cols].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Main evaluation
# --------------------------------------------------------------------------- #
def run_hindcast(
    corpus_path: Path | None = None,
    out_path: Path | None = None,
    n_nonbreach: int = 2000,
    seed: int = 42,
) -> dict:
    """A / B / A×B / A×B+SAR OOF evaluation on the 887-window corpus."""
    t_start = time.time()
    corpus = pd.read_parquet(str(corpus_path or CORPUS_PARQUET))
    y = corpus["breached"].values.astype(int)
    dates = pd.to_datetime(corpus["event_date"])
    logger.info("corpus: %d windows (%d events)", len(corpus), int(y.sum()))

    p_static, static_diag = _susceptibility_oof_with_corpus(
        corpus, n_nonbreach=n_nonbreach, seed=seed
    )
    p_dyn_raw, p_dyn, base_rate, dyn_diag = _dynamic_oof(corpus, seed)

    # Composition (spec §3.2) — odds-update where both tiers are present.
    from siren.risk.breach_likelihood import odds_update

    p_post = np.full(len(corpus), np.nan)
    for i in range(len(corpus)):
        if np.isfinite(p_static[i]) and np.isfinite(p_dyn[i]):
            p_post[i] = odds_update(
                float(p_static[i]), float(p_dyn[i]), base_rate
            )["p_posterior"]

    # A×B+SAR ablation: historical windows carry no SAR expansion
    # evidence — the bonus never fires; coverage is recorded, not assumed.
    sar_evidence_coverage = 0
    w_e = 0.0  # v1 frozen; promotion decided by this report, not prose

    variants = {
        "A_only_static": p_static,
        "B_only_dynamic": p_dyn,
        "AB_composed": p_post,
        "AB_SAR_bonus": p_post,  # + w_e·bonus — no SAR evidence exists
    }
    common = np.isfinite(p_static) & np.isfinite(p_dyn)
    y_common = y[common]

    ablation = {}
    for name, p in variants.items():
        entry = {
            "full_coverage": _metrics(y, p),
            "common_subset": _metrics(y_common, p[common]),
        }
        ablation[name] = entry
    ablation["AB_SAR_bonus"]["sar_evidence_coverage"] = sar_evidence_coverage
    ablation["AB_SAR_bonus"]["w_e"] = w_e
    ablation["AB_SAR_bonus"]["verdict"] = (
        "no SAR expansion evidence exists for historical windows — the "
        "bonus never fires; w_e stays 0.0 and Tier C remains "
        "reasons-only (spec §5.3 promotion rule)"
    )

    # Declared operating point (spec §10): 95th pct of negative OOF
    # composed scores → ~5% watchlist rate by construction.
    neg_scores = p_post[(y == 0) & np.isfinite(p_post)]
    threshold = (
        float(np.quantile(neg_scores, 1.0 - WATCHLIST_RATE))
        if len(neg_scores) else float("nan")
    )
    operating_point = _recall_far(y, p_post, threshold)
    operating_point["watchlist_rate_by_construction"] = WATCHLIST_RATE
    operating_point["n_negatives_calibrating"] = int(len(neg_scores))

    # Temporal honesty view: the Tier-2 gate's post-2015 window.
    post = dates >= TEMPORAL_CUTOFF
    temporal_view = {
        "cutoff": str(TEMPORAL_CUTOFF.date()),
        "n_windows": int(post.sum()),
        "AB_composed": _metrics(y[post], p_post[post]),
        "B_only_dynamic": _metrics(y[post], p_dyn[post]),
        "A_only_static": _metrics(y[post], p_static[post]),
        "operating_point": _recall_far(y[post], p_post[post], threshold),
    }

    # Misses table: events below the operating point, with drivers.
    miss_mask = (y == 1) & np.isfinite(p_post) & (p_post < threshold)
    ctx = _event_context()
    misses: list[dict] = []
    for i in np.where(miss_mask)[0]:
        row = corpus.iloc[i]
        driver, mechanism, lake_name = None, None, None
        if row["neg_kind"] == "event":
            j = int(str(row["sample_id"]).split("_")[1])
            if j < len(ctx):
                driver = ctx.iloc[j]["Driver_GLOF"]
                mechanism = ctx.iloc[j]["Mechanism"]
                lake_name = ctx.iloc[j]["Lake_name"]
        misses.append({
            "sample_id": row["sample_id"],
            "event_date": str(pd.Timestamp(row["event_date"]).date()),
            "lake_name": lake_name,
            "p_static": round(float(p_static[i]), 4)
            if np.isfinite(p_static[i]) else None,
            "p_dynamic": round(float(p_dyn[i]), 4)
            if np.isfinite(p_dyn[i]) else None,
            "p_posterior": round(float(p_post[i]), 4),
            "driver_glof": driver,
            "mechanism": mechanism,
        })
    driver_counts: dict[str, int] = {}
    for m in misses:
        key = str(m["driver_glof"]) if m["driver_glof"] else "unknown"
        driver_counts[key] = driver_counts.get(key, 0) + 1

    report = {
        "method": "breach_likelihood_hindcast_v1",
        "code_version": "siren-v2.0-hindcast-v1",
        "corpus": {
            "path": str((corpus_path or CORPUS_PARQUET).name),
            "n_windows": int(len(corpus)),
            "n_events": int(y.sum()),
            "neg_kind_counts": corpus["neg_kind"].value_counts().to_dict(),
            "date_range": [
                str(dates.min().date()), str(dates.max().date()),
            ],
        },
        "base_rate": base_rate,
        "oof_p_static": static_diag,
        "oof_p_dynamic": dyn_diag,
        "ablation": ablation,
        "declared_operating_point": {
            "rule": (
                f"95th percentile of negative OOF composed scores "
                f"(~{WATCHLIST_RATE:.0%} watchlist rate by construction)"
            ),
            "threshold": round(threshold, 4),
            "recall": operating_point["recall"],
            "far": operating_point["far"],
            "confusion": {
                k: operating_point[k] for k in ("tp", "fp", "fn", "tn")
            },
            "n_negatives_calibrating": operating_point[
                "n_negatives_calibrating"
            ],
        },
        "temporal_view_post_2015": temporal_view,
        "misses": {
            "n_events_below_threshold": int(miss_mask.sum()),
            "n_events_total_composed": int(
                ((y == 1) & np.isfinite(p_post)).sum()
            ),
            "driver_counts": driver_counts,
            "table": misses,
        },
        "evidence_bonus_decision": {
            "w_e": w_e,
            "promoted": False,
            "reason": (
                "ablation could not evaluate the bonus — no historical "
                "window carries SAR expansion evidence (coverage 0); "
                "the §5.3 promotion rule requires a measured recall "
                "improvement, so w_e stays 0.0 and Tier C remains "
                "reasons-only"
            ),
        },
        "caveats": [
            "p_static OOF comes from the susceptibility dataset's "
            "spatial folds — corpus windows are scored by the fold "
            "holding out their block, but the fold models were trained "
            "on a different negative sample than the corpus's",
            "the Platt sidecar was fitted on these OOF p_dynamic scores "
            "(in-sample calibrator, out-of-fold booster)",
            "pre-2015 windows are scored by models trained on later "
            "windows within other blocks — the post-2015 temporal view "
            "is the forecasting-honest subset",
        ],
        "seed": seed,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    out = out_path or REPORT_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    logger.info(
        "hindcast: A×B AUC=%s Brier=%s | operating point threshold=%.4f "
        "recall=%.3f FAR=%.3f — %s",
        ablation["AB_composed"]["common_subset"]["roc_auc"],
        ablation["AB_composed"]["common_subset"]["brier"],
        threshold, operating_point["recall"], operating_point["far"], out,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--n-nonbreach", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    report = run_hindcast(
        corpus_path=args.corpus, out_path=args.out,
        n_nonbreach=args.n_nonbreach, seed=args.seed,
    )
    print(json.dumps({
        "ablation_common_subset": {
            k: v["common_subset"]
            for k, v in report["ablation"].items()
            if "common_subset" in v
        },
        "declared_operating_point": report["declared_operating_point"],
        "misses_summary": {
            "below_threshold": report["misses"]["n_events_below_threshold"],
            "driver_counts": report["misses"]["driver_counts"],
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
