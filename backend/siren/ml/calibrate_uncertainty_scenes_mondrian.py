"""Scene-conditional (Mondrian) whole-scene conformal — Level 2.2 symmetric-gate probe.

The σ-normalized eval (``calibrate_uncertainty_scenes_sigma.py``) fixed the
under-coverage direction at n=17 but still fails the symmetric ±5% gate:
15/17 in band, and both residual misses are *over*-coverage
(``unfrozen_desc`` 0.9502 vs the 0.95 ceiling — a 0.0002 miss;
``monsoon_2024_desc4`` 0.963 — MC σ is conservative on an easy scene).
A single pooled q* cannot be simultaneously right for scenes whose
normalized-score distributions differ; DL_PRIMARY_ROADMAP §5.1 names
scene-conditional quantiles as the remaining plausible fix.

This script evaluates **Mondrian conformal**: scenes are binned by a
runtime-computable whole-scene statistic (no gold labels needed at
inference), and each bin calibrates its own σ-normalized quantile from
the other scenes in the same bin — leave-one-scene-out, so no scene
contributes to its own quantile or its own bin edges.

Conditioning statistics (all computable from the MC output alone):

* ``sigma_scene``      — mean σ_t1 over every scene pixel
* ``prob_scene``       — mean p̂_t1 over every scene pixel
* ``sigma_predwater``  — mean σ_t1 over pixels with p̂_t1 ≥ τ
* ``prob_predwater``   — mean p̂_t1 over pixels with p̂_t1 ≥ τ

Bin edges are the K-1 quantiles (K ∈ {2, 3}) of the statistic over the
*calibration* scenes (per-fold edges under LOSO; pooled edges at
deployment). A fold whose bin holds <2 calibration scenes or <100
calibration pixels falls back to the pooled quantile — recorded per
scene. All variants are reported side-by-side with the fixed-width and
pooled-σ baselines on identical MC draws; the multiple-variant surface
is part of the honest record, not a selection secret.

This script does NOT write the per-checkpoint sidecar — deployment is a
separate, explicit step that only follows a symmetric-gate pass here.

Usage:
    python -m siren.ml.calibrate_uncertainty_scenes_mondrian \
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
from siren.ml.calibrate_uncertainty_scenes_sigma import (
    SIGMA_EPS,
    _loso_coverage,
    _scene_mean_and_std,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_OUT = (
    REPO_ROOT / "models" / "checkpoints"
    / "imja_scene_conformal_mondrian_eval.json"
)
SCORES_NPZ = (
    REPO_ROOT / "models" / "checkpoints"
    / "imja_scene_conformal_mondrian_scores.npz"
)
PREDWATER_TAU = 0.30  # engine.default_threshold for the 6-channel contract
MIN_BIN_CAL_SCENES = 2
MIN_BIN_CAL_PX = 100

# Pre-specified variant grid — every combination is evaluated and reported.
MONDRIAN_STATISTICS = (
    "sigma_scene",
    "prob_scene",
    "sigma_predwater",
    "prob_predwater",
)
MONDRIAN_BIN_COUNTS = (2, 3)


def mondrian_statistic_value(
    statistic: str,
    mean_p: np.ndarray,
    sigma: np.ndarray,
    tau: float = PREDWATER_TAU,
) -> float:
    """Whole-scene conditioning statistic from the MC output alone.

    Runtime-computable by definition: takes only the MC mean-probability
    and σ maps — never a label. ``*_predwater`` variants restrict to
    pixels the model itself flags as water (p̂ ≥ τ), falling back to the
    unrestricted mean when no pixel clears τ.
    """
    if statistic not in (
        "sigma_scene",
        "prob_scene",
        "sigma_predwater",
        "prob_predwater",
    ):
        raise ValueError(f"unknown mondrian statistic: {statistic}")
    if statistic == "sigma_scene":
        return float(sigma.mean())
    if statistic == "prob_scene":
        return float(mean_p.mean())
    waterish = mean_p >= tau
    if not waterish.any():
        return (
            float(sigma.mean()) if statistic == "sigma_predwater"
            else float(mean_p.mean())
        )
    if statistic == "sigma_predwater":
        return float(sigma[waterish].mean())
    return float(mean_p[waterish].mean())


def mondrian_bin_edges(values: list[float], k: int) -> list[float]:
    """K-1 interior quantile edges of the scene statistic, deduplicated.

    Degenerate when the statistic has heavy ties (edges collapse) — the
    caller treats a shorter edge list as fewer bins, which is the honest
    behaviour for a tied statistic.
    """
    if k < 2:
        raise ValueError(f"bin count must be ≥ 2, got {k}")
    levels = [i / k for i in range(1, k)]
    qs = np.quantile(np.asarray(values, dtype=np.float64), levels)
    edges: list[float] = []
    for q in qs:
        if not edges or q > edges[-1]:
            edges.append(float(q))
    return edges


def mondrian_bin_index(value: float, edges: list[float]) -> int:
    """Bin index 0..len(edges) for a statistic value (right-open bins).

    ``side="right"`` places a value exactly equal to an edge in the
    upper bin. Real statistics are float means over thousands of pixels
    (exact ties do not occur); with heavy ties the edges deduplicate to
    fewer bins instead, which is the honest behaviour for a tied
    statistic.
    """
    return int(np.searchsorted(np.asarray(edges), value, side="right"))


def _loso_mondrian_coverage(
    norm_scores: list[np.ndarray],
    stats: list[float],
    k: int,
    alpha: float,
) -> tuple[list[dict], float]:
    """LOSO per-scene coverage under bin-conditioned σ-normalized quantiles.

    For held-out scene i: edges come from the other scenes' statistics,
    the quantile from the other scenes' normalized scores in scene i's
    bin. Falls back to the pooled (all-other-scenes) quantile when the
    bin is too small to calibrate — the fallback is recorded per scene.
    Returns (per_scene records, fraction of scenes that used the pooled
    fallback).
    """
    per_scene: list[dict] = []
    fallbacks = 0
    for i, s in enumerate(norm_scores):
        others = [j for j in range(len(norm_scores)) if j != i]
        edges = mondrian_bin_edges([stats[j] for j in others], k)
        b = mondrian_bin_index(stats[i], edges)
        bin_members = [
            j for j in others if mondrian_bin_index(stats[j], edges) == b
        ]
        cal = [norm_scores[j] for j in bin_members]
        n_cal_scenes = len(cal)
        cal_px = int(sum(len(c) for c in cal))
        used = "bin"
        if n_cal_scenes < MIN_BIN_CAL_SCENES or cal_px < MIN_BIN_CAL_PX:
            cal = [norm_scores[j] for j in others]
            used = "pooled_fallback"
            fallbacks += 1
        scores_cal = np.concatenate(cal)
        n = len(scores_cal)
        q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        q_star = float(np.quantile(scores_cal, q_level))
        per_scene.append({
            "bin_index": b,
            "bin_edges": [round(e, 6) for e in edges],
            "n_bin_cal_scenes": n_cal_scenes,
            "n_bin_cal_px": cal_px,
            "quantile_source": used,
            "q_star_from_other_scenes": round(q_star, 6),
            "empirical_coverage": round(float(np.mean(s <= q_star)), 4),
        })
    return per_scene, fallbacks / len(norm_scores)


def _deployment_mondrian_quantiles(
    norm_scores: list[np.ndarray],
    stats: list[float],
    k: int,
    alpha: float,
) -> dict:
    """Deployable configuration: pooled edges + per-bin quantiles.

    This is what the sidecar would carry — calibrated on ALL scenes (the
    LOSO gate above is the honest out-of-sample estimate; this is the
    in-sample deployment configuration).
    """
    edges = mondrian_bin_edges(stats, k)
    quantiles: list[float] = []
    bin_cov: list[float] = []
    for b in range(len(edges) + 1):
        members = [
            s for s, st in zip(norm_scores, stats)
            if mondrian_bin_index(st, edges) == b
        ]
        if not members:
            quantiles.append(float("nan"))
            bin_cov.append(float("nan"))
            continue
        cal = np.concatenate(members)
        n = len(cal)
        q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        q_star = float(np.quantile(cal, q_level))
        quantiles.append(round(q_star, 6))
        bin_cov.append(round(float(np.mean(cal <= q_star)), 4))
    return {
        "bin_edges": [round(e, 6) for e in edges],
        "bin_quantiles_sigma": quantiles,
        "bin_pooled_coverage": bin_cov,
        "bin_scene_counts": [
            sum(
                1 for st in stats
                if mondrian_bin_index(st, edges) == b
            )
            for b in range(len(edges) + 1)
        ],
    }


def run_mondrian_conformal(
    checkpoint: Path,
    n_samples: int = 20,
    confidence_level: float = 0.90,
    seed: int = 42,
    dropout: float = 0.10,
    device: str = "cpu",
    out_path: Path | None = None,
) -> dict:
    """Fixed / σ / Mondrian LOSO conformal on identical in-scope MC draws."""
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
    tau = engine.default_threshold
    t_start = time.time()
    raw_scores: list[np.ndarray] = []
    norm_scores: list[np.ndarray] = []
    stats_by_variant: dict[str, list[float]] = {
        s: [] for s in MONDRIAN_STATISTICS
    }
    scene_meta: list[dict] = []
    npz_arrays: dict[str, np.ndarray] = {}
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
        for stat in MONDRIAN_STATISTICS:
            stats_by_variant[stat].append(
                mondrian_statistic_value(stat, mean_p, std_p, tau)
            )
        scene_meta.append({
            "pair": entry["pair"],
            "t1": entry["t1"],
            "n_labelled_px": int(valid.sum()),
            "label_water_frac": round(float(water[valid].mean()), 4),
            "mean_prob_labelled": round(float(mean_p[valid].mean()), 4),
            "mean_sigma_labelled": round(float(sigma.mean()), 4),
        })
        npz_arrays[f"{entry['pair']}_scores_norm"] = norm_scores[-1]
        npz_arrays[f"{entry['pair']}_sigma"] = sigma
        npz_arrays[f"{entry['pair']}_mean_p"] = mean_p[valid]
        npz_arrays[f"{entry['pair']}_y"] = water[valid].astype(np.float64)
        logger.info(
            "%s (t1=%s): %d px, water-frac %.3f, mean σ %.4f",
            entry["pair"], entry["t1"], int(valid.sum()),
            float(water[valid].mean()), float(sigma.mean()),
        )
    npz_arrays["scene_stats"] = np.array(
        [stats_by_variant[s] for s in MONDRIAN_STATISTICS], dtype=np.float64
    )
    npz_arrays["stat_names"] = np.array(MONDRIAN_STATISTICS, dtype=object)
    npz_arrays["pair_names"] = np.array(
        [m["pair"] for m in scene_meta], dtype=object
    )

    # Baselines on identical draws.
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

    # Mondrian variants — every pre-specified combination, all reported.
    mondrian_results = _evaluate_mondrian_variants(
        norm_scores, stats_by_variant, scene_meta, alpha, confidence_level
    )
    diagnostics = _coverage_diagnostics(
        norm_scores, stats_by_variant, scene_meta, confidence_level
    )

    report = {
        "method": "split_conformal_mc_dropout_sigma_mondrian_loso",
        "checkpoint": checkpoint.name,
        "dropout_rate": dropout,
        "n_samples": n_samples,
        "confidence_level": confidence_level,
        "sigma_eps": SIGMA_EPS,
        "predwater_tau": tau,
        "per_scene": scene_meta,
        "n_scenes": len(scene_meta),
        "fixed_width": {
            "pooled_q": round(q_raw, 6),
            "pooled_coverage": round(cov_raw, 4),
            "scenes_in_band": raw_in,
        },
        "sigma_normalized": {
            "pooled_q": round(q_norm, 6),
            "pooled_coverage": round(cov_norm, 4),
            "scenes_in_band": norm_in,
        },
        "mondrian_variants": mondrian_results,
        "diagnostics": diagnostics,
        "gate_criterion": (
            f"per-scene LOSO coverage within ±{GATE_COVERAGE_TOL} of "
            f"nominal {confidence_level} on all {len(scene_meta)} scenes"
        ),
        "multiple_variant_caveat": (
            f"{len(MONDRIAN_STATISTICS) * len(MONDRIAN_BIN_COUNTS)} "
            "pre-specified Mondrian variants are evaluated and reported "
            "together; a single passing variant among many is weaker "
            "evidence than a pre-registered single scheme — deployment "
            "requires the variant to also be stable under the "
            "calibration/runtime statistic definition and to beat the "
            "baselines, not merely to pass once."
        ),
        "bin_edge_note": (
            "LOSO folds derive bin edges from the 16 calibration scenes "
            "(no held-out leakage); the deployment configuration uses "
            "pooled edges over all scenes."
        ),
        "seed": seed,
        "device": device,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    out = out_path or REPORT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(SCORES_NPZ, **npz_arrays)

    passing = [
        k for k, v in mondrian_results.items() if v["gate_passed"]
    ]
    logger.info(
        "Mondrian conformal: baselines fixed %d/%d, σ %d/%d; variants "
        "passing symmetric gate: %s — %s",
        raw_in, len(scene_meta), norm_in, len(scene_meta),
        passing or "none", out,
    )
    return report


def _evaluate_mondrian_variants(
    norm_scores: list[np.ndarray],
    stats_by_variant: dict[str, list[float]],
    scene_meta: list[dict],
    alpha: float,
    confidence_level: float,
) -> dict[str, dict]:
    """Evaluate every pre-specified Mondrian variant under LOSO.

    Mutates ``scene_meta`` entries with per-variant coverage records.
    Shared by the GPU run and the offline ``--analyze`` path.
    """
    mondrian_results: dict[str, dict] = {}
    for stat in MONDRIAN_STATISTICS:
        for k in MONDRIAN_BIN_COUNTS:
            key = f"{stat}_k{k}"
            per, fallback_frac = _loso_mondrian_coverage(
                norm_scores, stats_by_variant[stat], k, alpha
            )
            for meta, m in zip(scene_meta, per):
                meta[f"mondrian_{key}"] = m
                meta[f"mondrian_{key}_in_band"] = (
                    abs(m["empirical_coverage"] - confidence_level)
                    <= GATE_COVERAGE_TOL
                )
            in_band = sum(
                m[f"mondrian_{key}_in_band"] for m in scene_meta
            )
            coverages = [
                m[f"mondrian_{key}"]["empirical_coverage"]
                for m in scene_meta
            ]
            # Deployment configuration: pooled edges + per-bin quantiles.
            dep = _deployment_mondrian_quantiles(
                norm_scores, stats_by_variant[stat], k, alpha
            )
            # One-sided floor (PRD §9.7.4): no scene under-covers beyond
            # the tolerance AND every calibrated bin reaches the floor.
            floor_passed = (
                len(scene_meta) >= MIN_SCENES
                and all(
                    c >= confidence_level - GATE_COVERAGE_TOL
                    for c in coverages
                )
                and all(
                    c >= confidence_level - GATE_COVERAGE_TOL
                    for c in dep["bin_pooled_coverage"]
                    if not np.isnan(c)
                )
            )
            mondrian_results[key] = {
                "statistic": stat,
                "bin_count": k,
                "scenes_in_band": in_band,
                "min_coverage": round(min(coverages), 4),
                "max_coverage": round(max(coverages), 4),
                "pooled_fallback_frac": round(fallback_frac, 4),
                "gate_passed": in_band == len(scene_meta),
                "gate_passed_one_sided": floor_passed,
                "deployment_config": dep,
            }
    return mondrian_results


def _coverage_diagnostics(
    norm_scores: list[np.ndarray],
    stats_by_variant: dict[str, list[float]],
    scene_meta: list[dict],
    confidence_level: float,
) -> dict:
    """Why scene-level conditioning cannot fix the residual misses.

    Correlates each runtime-computable scene statistic (and two
    label-derived references) with the pooled-σ per-scene coverage, and
    isolates the near-identical-marginals pair that defeats every
    scene-level scheme.
    """
    cov = np.array([
        m["sigma_normalized"]["empirical_coverage"] for m in scene_meta
    ])
    diag: dict[str, dict] = {}
    for stat, values in stats_by_variant.items():
        v = np.asarray(values)
        diag[stat] = {
            "runtime_computable": True,
            "pearson_r_vs_sigma_coverage": round(
                float(np.corrcoef(cov, v)[0, 1]), 3
            ),
        }
    # Label-derived references — NOT runtime-computable; they bound what
    # any scene-level scheme could achieve.
    mean_score = np.array([float(s.mean()) for s in norm_scores])
    p90_score = np.array([float(np.quantile(s, 0.9)) for s in norm_scores])
    diag["mean_score_labelled"] = {
        "runtime_computable": False,
        "pearson_r_vs_sigma_coverage": round(
            float(np.corrcoef(cov, mean_score)[0, 1]), 3
        ),
    }
    diag["p90_score_labelled"] = {
        "runtime_computable": False,
        "pearson_r_vs_sigma_coverage": round(
            float(np.corrcoef(cov, p90_score)[0, 1]), 3
        ),
    }
    return {
        "statistic_coverage_correlations": diag,
        "finding": (
            "Runtime-computable scene statistics correlate weakly with "
            "per-scene σ-normalized coverage; the strongest correlates "
            "(the scene's own score mean/p90) are label-derived and "
            "unavailable at inference. The high-σ scenes split into "
            "'high σ but accurate' (monsoon_2024_desc4, over-covers) "
            "and 'high σ and inaccurate' (monsoon_2024_desc9, in band) "
            "with nearly identical scene marginals — no scene-level "
            "conditioning can separate them."
        ),
    }


def analyze_scores_npz(
    npz_path: Path,
    confidence_level: float = 0.90,
    out_path: Path | None = None,
) -> dict:
    """Recompute every variant + diagnostics from the cached npz scores.

    Offline re-analysis — no torch, no GPU, no raster reads. The npz is
    written by ``run_mondrian_conformal`` and carries the per-scene
    labelled-pixel normalized scores plus the whole-scene statistics, so
    variant re-analysis never needs to re-run the model.
    """
    alpha = 1.0 - confidence_level
    z = np.load(npz_path, allow_pickle=True)
    pair_names = [str(p) for p in z["pair_names"]]
    stat_names = [str(s) for s in z["stat_names"]]
    stats_matrix = z["scene_stats"]
    norm_scores = [z[f"{p}_scores_norm"] for p in pair_names]
    raw_scores = [
        z[f"{p}_scores_norm"] * (z[f"{p}_sigma"] + SIGMA_EPS)
        for p in pair_names
    ]
    stats_by_variant = {
        stat: [float(v) for v in stats_matrix[i]]
        for i, stat in enumerate(stat_names)
    }
    scene_meta: list[dict] = [
        {"pair": p, "n_labelled_px": int(len(z[f"{p}_scores_norm"]))}
        for p in pair_names
    ]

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

    mondrian_results = _evaluate_mondrian_variants(
        norm_scores, stats_by_variant, scene_meta, alpha, confidence_level
    )
    diagnostics = _coverage_diagnostics(
        norm_scores, stats_by_variant, scene_meta, confidence_level
    )

    report = {
        "method": "split_conformal_mc_dropout_sigma_mondrian_loso",
        "mode": "analyze_from_npz",
        "scores_npz": npz_path.name,
        "confidence_level": confidence_level,
        "sigma_eps": SIGMA_EPS,
        "per_scene": scene_meta,
        "n_scenes": len(scene_meta),
        "fixed_width": {
            "pooled_q": round(q_raw, 6),
            "pooled_coverage": round(cov_raw, 4),
            "scenes_in_band": raw_in,
        },
        "sigma_normalized": {
            "pooled_q": round(q_norm, 6),
            "pooled_coverage": round(cov_norm, 4),
            "scenes_in_band": norm_in,
        },
        "mondrian_variants": mondrian_results,
        "diagnostics": diagnostics,
        "gate_criterion": (
            f"per-scene LOSO coverage within ±{GATE_COVERAGE_TOL} of "
            f"nominal {confidence_level} on all {len(scene_meta)} scenes"
        ),
    }
    out = out_path or REPORT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    logger.info(
        "Offline analysis from %s: fixed %d/%d, σ %d/%d, mondrian "
        "passing: %s",
        npz_path.name, raw_in, len(scene_meta), norm_in, len(scene_meta),
        [k for k, v in mondrian_results.items() if v["gate_passed"]]
        or "none",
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
    ap.add_argument(
        "--analyze", action="store_true",
        help="recompute variants from the cached scores npz — no GPU run",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.analyze:
        report = analyze_scores_npz(
            SCORES_NPZ, args.confidence_level, args.out
        )
    else:
        report = run_mondrian_conformal(
            checkpoint=args.checkpoint,
            n_samples=args.n_samples,
            confidence_level=args.confidence_level,
            seed=args.seed,
            dropout=args.dropout,
            device=args.device,
            out_path=args.out,
        )
    print(json.dumps({
        "fixed_width": report.get("fixed_width"),
        "sigma_normalized": report.get("sigma_normalized"),
        "mondrian_passing": [
            k for k, v in report.get("mondrian_variants", {}).items()
            if v.get("gate_passed")
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
