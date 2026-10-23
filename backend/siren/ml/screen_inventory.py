"""Breach-likelihood inventory screen — SIREN v2.0 (spec §5.2).

Batch runner composing the two calibrated judgment models across the
full ICIMOD glacial-lake inventory (31,698 lakes):

    Stage 1  susceptibility (Tier A)  -> p_static for every lake
    Stage 2  dynamic escalation (Tier B) -> p_dynamic for the top-N
             lakes with NASA POWER coverage (network — bonus script,
             Hard Rule 2: the runtime never fetches)
    Stage 3  compose() (risk/breach_likelihood.py) -> ranked watchlist

Feature builders are IMPORTED from ``train_susceptibility_spatial`` and
``dataset_dynamic_escalation`` — no re-derivation (spec §10.1). The
screen is deterministic given its inputs: fixed sort orders, seeded
nothing, ``generated_at`` + code version recorded in the artifact.

Outputs (committed artifacts):
    data/assets/breach_watchlist.json    ranked BreachLikelihood records
    data/assets/breach_watchlist.geojson the same lakes for MapView

Usage:
    python -m siren.ml.screen_inventory --top-n 100
    python -m siren.ml.screen_inventory --offline   # Stage 2 skipped
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from siren.ml import train_susceptibility_spatial as sus

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
WATCHLIST_JSON = REPO_ROOT / "data" / "assets" / "breach_watchlist.json"
WATCHLIST_GEOJSON = REPO_ROOT / "data" / "assets" / "breach_watchlist.geojson"
SUSCEPTIBILITY_MODEL = (
    REPO_ROOT / "models" / "checkpoints"
    / "xgboost_susceptibility_spatial.json"
)
ESCALATION_MODEL = (
    REPO_ROOT / "models" / "checkpoints" / "xgboost_dynamic_escalation.json"
)
HINDCAST_REPORT = (
    REPO_ROOT / "models" / "checkpoints"
    / "breach_likelihood_hindcast.json"
)
CODE_VERSION = "siren-v2.0-screen-v1"

# POWER daily latency: MERRA-2 daily files land ~2 days behind — the
# screen's "now" window ends there so the 30-day window is complete.
POWER_LAG_DAYS = 2


def _as_of_default() -> date:
    return datetime.now(UTC).date() - timedelta(days=POWER_LAG_DAYS)


def build_inventory_features() -> tuple[pd.DataFrame, list[str]]:
    """Measured Tier A features for every ICIMOD inventory lake.

    Imports the training pipeline's loaders/feature builders verbatim
    (spec §10.1): ICIMOD inventory + RGI glacier context, the same
    4-feature contract the susceptibility model was trained on. Rows
    with missing measured fields are kept with NaN features — the
    caller degrades them to ``p_static=None`` (never imputed).
    """
    icimod = sus._load_icimod()
    df = pd.DataFrame({
        "lake_id": icimod["ID"].astype(str),
        # The inventory ships point columns (the GL_lat_lon ids encode
        # them); geometries are lake polygons — centroid-only access
        # would be a re-derivation of the measured fields.
        "lat": pd.to_numeric(icimod["Latitude"], errors="coerce"),
        "lon": pd.to_numeric(icimod["Longitude"], errors="coerce"),
        "lake_elev_m": pd.to_numeric(icimod["Lake_Elev"], errors="coerce"),
        "lake_area_km2": pd.to_numeric(icimod["Area"], errors="coerce") / 1e6,
    })
    glaciers = sus._load_rgi_glaciers()
    df = sus._glacier_features(df, glaciers)
    df["log_lake_area_km2"] = np.log1p(df["lake_area_km2"].clip(lower=0))
    df["log_dist_glacier_m"] = np.log1p(df["dist_glacier_m"].clip(lower=0))
    df["log_glacier_area_10km"] = np.log1p(
        df["glacier_area_10km_m2"] / 1e6
    )
    return df, list(sus.FEATURE_NAMES)


def stage1_score_static(
    df: pd.DataFrame, features: list[str],
) -> tuple[np.ndarray, np.ndarray, object]:
    """Tier A: calibrated p_static for every feature-complete lake.

    NaN-feature rows score NaN (degraded — the caller records them as
    ``p_static=None``, never imputed). Returns (calibrated, raw,
    scorer) — raw is the tie-break for isotonic-saturated lakes, the
    scorer is reused for full SHAP reasons on the top-ranked lakes.
    """
    from siren.risk.susceptibility import (
        SPATIAL_FEATURE_NAMES,
        SusceptibilityScorer,
    )

    # feature_names must match the spatial model's 4-feature contract —
    # the constructor default is the disqualified v1 6-feature set and
    # would mislabel the SHAP contributions (same wiring as
    # risk/shadow_evidence.py).
    scorer = SusceptibilityScorer(
        random_state=42, feature_names=tuple(SPATIAL_FEATURE_NAMES),
    )
    if not scorer.load_checkpoint(SUSCEPTIBILITY_MODEL):
        raise RuntimeError(
            f"susceptibility checkpoint not loadable: {SUSCEPTIBILITY_MODEL}"
        )
    X = df[features].values.astype(np.float32)
    p_cal, p_raw = scorer.predict_proba_batch(X, return_raw=True)
    missing = np.isnan(X).any(axis=1)
    p_cal[missing] = np.nan
    p_raw[missing] = np.nan
    return p_cal, p_raw, scorer


def stage2_score_dynamic(
    top: pd.DataFrame, as_of: date, delay_s: float = 0.4,
    offline: bool = False,
) -> list[dict | None]:
    """Tier B: trailing-30d POWER features -> p_dynamic for the top-N.

    Reuses the escalation dataset's fetcher + feature builder + cache
    layout (sample ids prefixed ``screen_`` so screen entries never
    collide with corpus caches; ``_cache_valid``'s event_date check
    applies unchanged). Offline → all None (degraded, never fabricated).
    """
    from siren.ml.dataset_dynamic_escalation import (
        CACHE_DIR,
        CLIM_YEARS,
        MIN_POWER_DATE,
        WINDOW_DAYS,
        _cache_path,
        _cache_valid,
        _fetch_with_retry,
        _window_features,
    )
    from siren.risk.dynamic_escalation import DynamicEscalationScorer

    scorer = DynamicEscalationScorer()
    if not scorer.load_checkpoint(ESCALATION_MODEL):
        raise RuntimeError(
            f"escalation checkpoint not loadable: {ESCALATION_MODEL}"
        )

    start = max(
        as_of - timedelta(days=WINDOW_DAYS + CLIM_YEARS * 366),
        MIN_POWER_DATE,
    )
    results: list[dict | None] = []
    for i, row in enumerate(top.itertuples(index=False)):
        sid = f"screen_{row.lake_id}"
        cpath = _cache_path(sid, "power")
        if not _cache_valid(cpath, as_of):
            if offline:
                results.append(None)
                continue
            data, err = _fetch_with_retry(
                row.lat, row.lon, start, as_of, delay_s, "power"
            )
            if data is None:
                logger.warning("POWER fetch failed %s (%s)", sid, err)
                results.append(None)
                continue
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps({
                "sample_id": sid, "lat": row.lat, "lon": row.lon,
                "event_date": str(as_of),
                "weather_source": "power",
                "station_elev_m": data.get("elevation"),
                "daily": data.get("daily", {}),
            }))
            time.sleep(delay_s)
        cache = json.loads(cpath.read_text())
        feats = _window_features(
            cache["daily"], as_of, cache.get("station_elev_m"),
            float(row.lake_elev_m),
        )
        if feats is None:
            logger.warning("incomplete POWER window for %s", sid)
            results.append(None)
            continue
        feats.update({
            "lake_elev_m": float(row.lake_elev_m),
            "log_lake_area_km2": float(row.log_lake_area_km2),
            "log_dist_glacier_m": float(row.log_dist_glacier_m),
            "log_glacier_area_10km": float(row.log_glacier_area_10km),
        })
        results.append(scorer.predict(feats))
        if (i + 1) % 25 == 0:
            logger.info("stage2: %d/%d scored", i + 1, len(top))
    return results


def _declared_threshold() -> float | None:
    """The hindcast's declared operating point, when §5.3 has run."""
    if not HINDCAST_REPORT.exists():
        return None
    rep = json.loads(HINDCAST_REPORT.read_text())
    return rep.get("declared_operating_point", {}).get("threshold")


def stage3_compose(
    df: pd.DataFrame, p_static: np.ndarray, p_static_raw: np.ndarray,
    dyn_results: list[dict | None], base_rate: float,
    sus_reasons: list[list[str] | None],
) -> list[dict]:
    """Tier A × Tier B -> ranked BreachLikelihood records (spec §3)."""
    from siren.risk.breach_likelihood import SarEvidence, compose

    records: list[dict] = []
    for df_i, row in enumerate(df.itertuples(index=False)):
        ps = p_static[df_i]
        ps = None if np.isnan(ps) else round(float(ps), 4)
        ps_raw = p_static_raw[df_i]
        ps_raw = None if np.isnan(ps_raw) else round(float(ps_raw), 4)
        dyn = dyn_results[df_i] if df_i < len(dyn_results) else None
        pd_ = None if dyn is None else dyn.get("p_dynamic")
        bl = compose(
            ps, pd_, SarEvidence(scope="no_sar_coverage"), base_rate,
            lake_id=row.lake_id,
            susceptibility_reasons=sus_reasons[df_i],
            escalation_reasons=(
                dyn.get("reasons") if dyn is not None else None
            ),
        )
        rec = bl.to_dict()
        rec["lat"] = round(float(row.lat), 6)
        rec["lon"] = round(float(row.lon), 6)
        rec["p_static_raw"] = ps_raw
        rec["p_static_percentile"] = None  # filled by the caller
        records.append(rec)
    return records


def run_inventory_screen(
    top_n: int = 100,
    as_of: date | None = None,
    offline: bool = False,
    out_json: Path | None = None,
    out_geojson: Path | None = None,
) -> dict:
    """Full screen: Stage 1 all lakes -> Stage 2 top-N -> Stage 3 compose."""
    as_of = as_of or _as_of_default()
    t0 = time.time()

    df, features = build_inventory_features()
    logger.info("inventory features: %d lakes", len(df))
    p_static, p_static_raw, scorer = stage1_score_static(df, features)

    # Stage 2 universe: top-N by p_static among feature-complete lakes.
    # Isotonic saturates the top of the distribution to exactly 1.0 —
    # ties are broken by the raw booster score (deterministic ranking).
    order = np.lexsort((-np.nan_to_num(p_static_raw, nan=-1.0),
                        -np.nan_to_num(p_static, nan=-1.0)))
    ranked = df.iloc[order].reset_index(drop=True)
    p_ranked = p_static[order]
    raw_ranked = p_static_raw[order]
    n_scoreable = int(np.isfinite(p_static).sum())
    top_n = min(top_n, n_scoreable)
    top = ranked.iloc[:top_n]

    # Full Tier A reasons (TreeSHAP top contributions) for the top-N —
    # the bulk batch path skips SHAP for speed; the watchlist carries
    # the explainable per-lake results (spec §3.3 item 1).
    sus_reasons: list[list[str] | None] = []
    X_top = top[features].values.astype(np.float32)
    for i in range(len(top)):
        if np.isnan(X_top[i]).any():
            sus_reasons.append(None)
            continue
        sus_reasons.append(scorer.predict(X_top[i]).reasons)

    dyn = stage2_score_dynamic(top, as_of, offline=offline)

    # base_rate: the escalation calibrator sidecar's training prevalence.
    from siren.risk.dynamic_escalation import DEFAULT_BASE_RATE

    cal_path = ESCALATION_MODEL.with_suffix(".calibration.json")
    base_rate = (
        float(json.loads(cal_path.read_text())["base_rate"])
        if cal_path.exists() else DEFAULT_BASE_RATE
    )

    records = stage3_compose(
        top, p_ranked, raw_ranked, dyn, base_rate, sus_reasons
    )
    scored = [r["p_static"] for r in records if r["p_static"] is not None]
    for r in records:
        if r["p_static"] is not None:
            r["p_static_percentile"] = round(
                100.0 * float(np.mean(np.array(scored) <= r["p_static"])), 2
            )

    threshold = _declared_threshold()
    for r in records:
        r["watchlist"] = (
            threshold is not None
            and r["breach_likelihood"] is not None
            and r["breach_likelihood"] >= threshold
        )

    # Final ranking: composed score desc; isotonic-saturated composed
    # ties (0.9999/1.0) broken by raw p_static — deterministic (Hard
    # Rule 6). Stage-2 selection order is by p_static; the watchlist
    # the coordinator sees is ordered by the composed product.
    records.sort(
        key=lambda r: (
            -(r["breach_likelihood"] if r["breach_likelihood"]
              is not None else -1.0),
            -(r["p_static_raw"] if r["p_static_raw"] is not None else -1.0),
        )
    )

    artifact = {
        "code_version": CODE_VERSION,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of": str(as_of),
        "inventory_source": str(sus.ICIMOD_SHP.relative_to(REPO_ROOT)),
        "n_inventory_lakes": int(len(df)),
        "n_scored_static": n_scoreable,
        "n_screened_dynamic": int(sum(d is not None for d in dyn)),
        "base_rate": base_rate,
        "declared_threshold": threshold,
        "threshold_source": (
            "breach_likelihood_hindcast.json declared_operating_point"
            if threshold is not None
            else "hindcast report not yet generated — ranked list only"
        ),
        "offline_stage2": offline,
        "records": records,
    }
    jout = out_json or WATCHLIST_JSON
    jout.parent.mkdir(parents=True, exist_ok=True)
    jout.write_text(json.dumps(artifact, indent=2) + "\n")

    feats = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [r["lon"], r["lat"]],
                },
                "properties": {
                    k: v for k, v in r.items() if k not in ("lat", "lon")
                },
            }
            for r in records
        ],
    }
    gout = out_geojson or WATCHLIST_GEOJSON
    gout.write_text(json.dumps(feats, indent=2) + "\n")

    logger.info(
        "screen: %d lakes scored (static), top %d screened (dynamic, "
        "offline=%s), threshold=%s — %s",
        n_scoreable, len(records), offline, threshold, jout,
    )
    logger.info("elapsed %.1fs", time.time() - t0)
    return artifact


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--as-of", type=str, default=None,
                    help="window end date YYYY-MM-DD (default: today-2d)")
    ap.add_argument("--offline", action="store_true",
                    help="skip Stage 2 fetches — p_dynamic stays None")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    as_of = (
        date.fromisoformat(args.as_of) if args.as_of else None
    )
    artifact = run_inventory_screen(
        top_n=args.top_n, as_of=as_of, offline=args.offline,
        out_json=args.out,
    )
    top = artifact["records"][:10]
    print(json.dumps({
        "n_scored_static": artifact["n_scored_static"],
        "n_screened_dynamic": artifact["n_screened_dynamic"],
        "declared_threshold": artifact["declared_threshold"],
        "top10": [
            {
                "lake_id": r["lake_id"],
                "breach_likelihood": r["breach_likelihood"],
                "p_static": r["p_static"],
                "p_dynamic": r["p_dynamic"],
                "degraded": r["degraded"],
            }
            for r in top
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
