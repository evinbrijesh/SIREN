"""σ-normalized whole-scene conformal (Level 2.2 mechanistic-fix probe).

``calibrate_uncertainty_scenes.py`` runs fixed-width split conformal:
the score is |mean_prob − gold_label| and a single pooled q* widens or
narrows nothing per scene. The n=10 rerun shows failures in *both*
directions — hard scenes under-cover, easy scenes over-cover — which a
fixed interval cannot adapt to.

This variant scores ``|mean_prob − gold| / (mc_std + eps)`` so the
interval scales with the model's own per-pixel MC-dropout σ: where the
model is genuinely less certain the interval is wider, where it is
confident it is tighter. If MC σ carries the scene-difficulty signal
(the deep-ensemble σ ranks desc3 hardest), LOSO coverage should
stabilise inside the 0.90 ± 0.05 band.

Outputs a side-by-side report of fixed-width vs σ-normalized coverage
on the identical LOSO protocol for direct comparison.

Usage:
    python -m siren.ml.calibrate_uncertainty_scenes_sigma \
        --checkpoint models/checkpoints/\
water_resunet_6ch_himalayan_adapter_multidate_mc.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import rasterio

from siren.ml.calibrate_uncertainty_scenes import (
    GATE_COVERAGE_TOL,
    MIN_SCENES,
    _in_scope_gold_pairs,
    _scene_labels,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_OUT = (
    REPO_ROOT / "models" / "checkpoints" / "imja_scene_conformal_sigma_eval.json"
)
SIGMA_EPS = 1e-3


def _scene_mean_and_std(engine, pre_db, post_db, n_samples, seed):
    """T-pass MC Dropout mean water prob + per-pixel std for the scene."""
    unc = engine.predict_change_uncertainty(
        pre_db, post_db, n_samples=n_samples, seed=seed
    )
    mean = unc["water_prob_t1"].astype(np.float64)
    var_key = next(
        (k for k in unc if "var" in k or "std" in k or "sigma" in k),
        None,
    )
    if var_key is None:
        raise RuntimeError(
            f"no variance key in predict_change_uncertainty output "
            f"{sorted(unc)}"
        )
    var = unc[var_key].astype(np.float64)
    return mean, np.sqrt(np.maximum(var, 0.0))


def _loso_coverage(scores_by_scene: list[np.ndarray], alpha: float):
    """Leave-one-scene-out conformal coverage per scene."""
    per_scene = []
    for i, s in enumerate(scores_by_scene):
        cal = np.concatenate(
            [scores_by_scene[j] for j in range(len(scores_by_scene)) if j != i]
        )
        n = len(cal)
        q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        q_star = float(np.quantile(cal, q_level))
        per_scene.append(
            {
                "q_star_from_other_scenes": round(q_star, 6),
                "empirical_coverage": round(float(np.mean(s <= q_star)), 4),
            }
        )
    all_s = np.concatenate(scores_by_scene)
    n_all = len(all_s)
    q_all = min(np.ceil((n_all + 1) * (1 - alpha)) / n_all, 1.0)
    q_star_pooled = float(np.quantile(all_s, q_all))
    pooled_cov = float(np.mean(all_s <= q_star_pooled))
    return per_scene, q_star_pooled, pooled_cov


def run_sigma_conformal(
    checkpoint: Path,
    n_samples: int = 20,
    confidence_level: float = 0.90,
    seed: int = 42,
    dropout: float = 0.10,
    device: str = "cpu",
    out_path: Path | None = None,
) -> dict:
    """Fixed-width vs σ-normalized LOSO conformal on in-scope scenes."""
    from siren.ml.engine import ChangeDetectionEngine
    from siren.ml.heldout_eval import calibrated_cache

    pairs = _in_scope_gold_pairs()
    if len(pairs) < MIN_SCENES:
        return {
            "status": "insufficient_scenes",
            "reason": (
                f"{len(pairs)} in-scope gold-complete scenes < "
                f"{MIN_SCENES} required"
            ),
            "gate_passed": False,
        }

    engine = ChangeDetectionEngine(
        weights_path=checkpoint, dropout=dropout, device=device
    )
    if not engine.is_ready:
        raise RuntimeError(f"checkpoint {checkpoint} failed to load")
    if not engine.has_dropout_layers():
        raise RuntimeError(
            f"engine has no dropout layers (dropout={dropout})"
        )

    alpha = 1.0 - confidence_level
    t_start = time.time()
    raw_scores: list[np.ndarray] = []
    norm_scores: list[np.ndarray] = []
    scene_meta: list[dict] = []
    for entry in pairs:
        tag = "asc" if entry["pair"].endswith("_asc") else "desc"
        cache_t0 = calibrated_cache(entry["t0"], tag)
        cache_t1 = calibrated_cache(entry["t1"], tag)
        with rasterio.open(cache_t0) as d:
            pre_db = d.read().astype(np.float32)
        with rasterio.open(cache_t1) as d:
            post_db = d.read().astype(np.float32)

        mean_p, std_p = _scene_mean_and_std(
            engine, pre_db, post_db, n_samples, seed
        )
        water, valid = _scene_labels(entry["t1"], cache_t1)
        scores = np.abs(mean_p[valid] - water[valid].astype(np.float64))
        sigma = std_p[valid]
        raw_scores.append(scores)
        norm_scores.append(scores / (sigma + SIGMA_EPS))
        scene_meta.append(
            {
                "pair": entry["pair"],
                "t1": entry["t1"],
                "n_labelled_px": int(valid.sum()),
                "label_water_frac": round(float(water[valid].mean()), 4),
                "mean_prob_labelled": round(float(mean_p[valid].mean()), 4),
                "mean_sigma_labelled": round(float(sigma.mean()), 4),
            }
        )
        logger.info(
            "%s (t1=%s): %d px, water-frac %.3f, mean σ %.4f",
            entry["pair"], entry["t1"], int(valid.sum()),
            float(water[valid].mean()), float(sigma.mean()),
        )

    per_raw, q_raw, cov_raw = _loso_coverage(raw_scores, alpha)
    per_norm, q_norm, cov_norm = _loso_coverage(norm_scores, alpha)

    for meta, r, n in zip(scene_meta, per_raw, per_norm):
        meta["fixed_width"] = r
        meta["sigma_normalized"] = n
        meta["fixed_width_in_band"] = (
            abs(r["empirical_coverage"] - confidence_level)
            <= GATE_COVERAGE_TOL
        )
        meta["sigma_normalized_in_band"] = (
            abs(n["empirical_coverage"] - confidence_level)
            <= GATE_COVERAGE_TOL
        )

    raw_in = sum(m["fixed_width_in_band"] for m in scene_meta)
    norm_in = sum(m["sigma_normalized_in_band"] for m in scene_meta)
    gate_norm = norm_in == len(scene_meta)

    # One-sided deployment floor (PRD §9.7.4, ratified 2026-09-29): for an
    # uncertainty product, under-coverage (interval too narrow) is the
    # dangerous direction; over-coverage is conservative. Passes iff no
    # scene under-covers beyond the tolerance, pooled coverage reaches the
    # nominal floor, and the scene set meets the minimum-size requirement.
    one_sided = (
        len(scene_meta) >= MIN_SCENES
        and all(
            m["sigma_normalized"]["empirical_coverage"]
            >= confidence_level - GATE_COVERAGE_TOL
            for m in scene_meta
        )
        and cov_norm >= confidence_level - GATE_COVERAGE_TOL
    )

    report = {
        "method": "split_conformal_mc_dropout_sigma_normalized_loso",
        "checkpoint": checkpoint.name,
        "dropout_rate": dropout,
        "n_samples": n_samples,
        "confidence_level": confidence_level,
        "sigma_eps": SIGMA_EPS,
        "per_scene": scene_meta,
        "n_scenes": len(scene_meta),
        "fixed_width": {
            "pooled_q": round(q_raw, 6),
            "pooled_coverage": round(cov_raw, 4),
            "scenes_in_band": raw_in,
            "min_coverage": round(
                min(m["fixed_width"]["empirical_coverage"] for m in scene_meta), 4
            ),
            "max_coverage": round(
                max(m["fixed_width"]["empirical_coverage"] for m in scene_meta), 4
            ),
        },
        "sigma_normalized": {
            "pooled_q": round(q_norm, 6),
            "pooled_coverage": round(cov_norm, 4),
            "scenes_in_band": norm_in,
            "min_coverage": round(
                min(m["sigma_normalized"]["empirical_coverage"] for m in scene_meta), 4
            ),
            "max_coverage": round(
                max(m["sigma_normalized"]["empirical_coverage"] for m in scene_meta), 4
            ),
        },
        "gate_passed_sigma_normalized": gate_norm,
        "gate_passed_one_sided": one_sided,
        "gate_criterion": (
            f"per-scene LOSO coverage within ±{GATE_COVERAGE_TOL} of "
            f"nominal {confidence_level} on all {len(scene_meta)} scenes"
        ),
        "gate_criterion_one_sided": (
            f"per-scene LOSO coverage ≥ {confidence_level - GATE_COVERAGE_TOL} "
            f"on all scenes (n≥{MIN_SCENES}) AND pooled ≥ "
            f"{confidence_level - GATE_COVERAGE_TOL} — over-coverage "
            "reported but not gated (benign direction); PRD §9.7.4 "
            "deployment floor"
        ),
        "note": (
            "σ-normalized scores are dimensionless (error / MC σ); the "
            "deployable interval is q*_norm × σ(x,y) per pixel. MC-"
            "dropout σ is weaker than deep-ensemble σ as a difficulty "
            "signal — compare mean_sigma_labelled against coverage "
            "outliers before drawing conclusions."
        ),
        "seed": seed,
        "device": device,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    out = out_path or REPORT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")

    # Per-checkpoint conformal sidecar — <stem>.conformal.json, the file
    # ChangeDetectionEngine prefers. This script owns it: the deployed
    # interval is σ-normalized (score_normalization="sigma"); the
    # fixed-width pooled q* is kept as the fallback quantile.
    sidecar = checkpoint.with_suffix(".conformal.json")
    sidecar.write_text(json.dumps({
        "method": (
            "split_conformal_mc_dropout_whole_scene_loso_sigma_normalized"
        ),
        "score_normalization": "sigma",
        "conformal_quantile_sigma": round(q_norm, 6),
        "sigma_eps": SIGMA_EPS,
        "conformal_quantile": round(q_raw, 6),
        "confidence_level": confidence_level,
        "gate_passed": gate_norm,
        "gate_passed_fixed_width": raw_in == len(scene_meta),
        "gate_passed_one_sided": one_sided,
        "calibration_domain": "imja_whole_scenes_gold_labels",
        "n_cal_scenes": len(scene_meta),
        "n_samples": n_samples,
        "dropout_rate": dropout,
        "report": out.name,
    }, indent=2) + "\n")
    logger.info(
        "σ-normalized conformal: %d/%d in band (fixed-width %d/%d) — %s",
        norm_in, len(scene_meta), raw_in, len(scene_meta), out,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--confidence-level", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu",
                    help="torch device (cpu|cuda) — recorded in the report")
    ap.add_argument("--out", type=Path, default=REPORT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    report = run_sigma_conformal(
        checkpoint=args.checkpoint,
        n_samples=args.n_samples,
        confidence_level=args.confidence_level,
        seed=args.seed,
        dropout=args.dropout,
        device=args.device,
        out_path=args.out,
    )
    print(json.dumps({
        "gate_passed_sigma_normalized": report.get(
            "gate_passed_sigma_normalized"
        ),
        "sigma_normalized": report.get("sigma_normalized"),
        "fixed_width": report.get("fixed_width"),
    }, indent=2))
    return 0 if report.get("gate_passed_sigma_normalized") else 1


if __name__ == "__main__":
    sys.exit(main())
