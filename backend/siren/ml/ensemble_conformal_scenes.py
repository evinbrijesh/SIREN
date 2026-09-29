"""Deep-ensemble whole-scene conformal calibration (Level 2.2 alternative).

``calibrate_uncertainty_scenes.py`` runs the *MC-dropout* variant of the
Level 2.2 gate: T stochastic passes of one dropout-native checkpoint,
conformal score ``|mean_prob − gold|``, leave-one-scene-out coverage on
the ≥3 in-scope gold scenes. That gate FAILED (coverage 0.816–0.931 vs
0.90±0.05) — dropout σ is a weak epistemic signal at whole-scene scale.

This script evaluates the deep-ensemble alternative on the *identical*
protocol: N adapter checkpoints trained with different seeds on
bootstrap resamples (``lake_adapter_finetune --bag --seed``) each run
one deterministic eval-mode forward per scene. Two score variants:

  * **fixed-width (primary, gate-comparable):** ``|ens_mean − gold|``
    — exactly the MC-dropout protocol with the ensemble mean in place
    of the dropout mean. Directly answers "does the ensemble mean map
    calibrate better than the dropout mean map".
  * **σ-normalized (secondary, descriptive):** ``|ens_mean − gold| /
    (σ_ens + ε)`` — an adaptive conformal score where ensemble
    disagreement actually enters the interval width. Fixed-width
    conformal cannot see σ at all; this variant is where an ensemble
    could add value beyond the mean.

Also reported: per-scene ensemble σ stats and the member-disagreement
level (mean per-pixel σ on labelled pixels) so a degenerate ensemble
(near-identical members → σ≈0) is visible in the report rather than
silently passing through the mean.

Deployment honesty: an ensemble is not a single checkpoint — wiring it
into ``ChangeDetectionEngine`` would need real plumbing (member set,
forward loop, sidecar contract). This evaluation only writes a report;
no conformal sidecar is produced.

Usage:
    python -m siren.ml.ensemble_conformal_scenes \
        --checkpoints models/checkpoints/ensemble/*seed*.pt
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

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
REPORT_OUT = (
    REPO_ROOT / "models" / "checkpoints" / "ensemble_conformal_eval.json"
)
DROPOUT_REPORT = (
    REPO_ROOT / "models" / "checkpoints" / "imja_scene_conformal_eval.json"
)
GATE_COVERAGE_TOL = 0.05   # same as calibrate_uncertainty_scenes
MIN_SCENES = 3
SIGMA_EPS = 1e-3


def _loso_coverage(scenes_scores: list[np.ndarray],
                   confidence_level: float) -> tuple[list[dict], float, float]:
    """Leave-one-scene-out coverage + pooled quantile for a score set.

    Returns (per_scene, q_star_pooled, pooled_coverage).
    """
    alpha = 1.0 - confidence_level
    per_scene = []
    for i, s in enumerate(scenes_scores):
        cal = np.concatenate(
            [scenes_scores[j] for j in range(len(scenes_scores)) if j != i]
        )
        n = len(cal)
        q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        q_star = float(np.quantile(cal, q_level))
        cov = float(np.mean(s <= q_star))
        per_scene.append({
            "q_star_from_other_scenes": round(q_star, 6),
            "empirical_coverage": round(cov, 4),
            "coverage_error": round(abs(cov - confidence_level), 4),
        })
    all_scores = np.concatenate(scenes_scores)
    n_all = len(all_scores)
    q_level_all = min(np.ceil((n_all + 1) * (1 - alpha)) / n_all, 1.0)
    q_pooled = float(np.quantile(all_scores, q_level_all))
    pooled_cov = float(np.mean(all_scores <= q_pooled))
    return per_scene, q_pooled, pooled_cov


def run_ensemble_conformal(
    checkpoints: list[Path],
    confidence_level: float = 0.90,
    seed: int = 42,
    out_path: Path | None = None,
    device: str = "cpu",
) -> dict:
    """LOSO conformal on in-scope gold scenes, ensemble mean + σ."""
    from siren.ml.calibrate_uncertainty_scenes import (
        _in_scope_gold_pairs,
        _scene_labels,
    )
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

    engines = []
    for ckpt in checkpoints:
        eng = ChangeDetectionEngine(
            weights_path=Path(ckpt), dropout=0.10, device=device
        )
        if not eng.is_ready:
            raise RuntimeError(f"member checkpoint {ckpt} failed to load")
        eng.model.eval()  # pure ensemble: deterministic member forwards
        engines.append(eng)
    logger.info("Loaded %d ensemble members", len(engines))

    t_start = time.time()
    scenes: list[dict] = []
    for entry in pairs:
        tag = "asc" if entry["pair"].endswith("_asc") else "desc"
        cache_t0 = calibrated_cache(entry["t0"], tag)
        cache_t1 = calibrated_cache(entry["t1"], tag)
        with rasterio.open(cache_t0) as d:
            pre_db = d.read().astype(np.float32)
        with rasterio.open(cache_t1) as d:
            post_db = d.read().astype(np.float32)

        member_probs = np.stack([
            eng._forward_logits(eng._build_input(pre_db, post_db))
            for eng in engines
        ])  # (N, H, W)
        mean_p = member_probs.mean(axis=0).astype(np.float64)
        sigma = member_probs.std(axis=0).astype(np.float64)

        water, valid = _scene_labels(entry["t1"], cache_t1)
        scores = np.abs(mean_p[valid] - water[valid].astype(np.float64))
        scores_norm = scores / (sigma[valid] + SIGMA_EPS)
        scenes.append({
            "pair": entry["pair"],
            "t1": entry["t1"],
            "n_labelled_px": int(valid.sum()),
            "label_water_frac": round(float(water[valid].mean()), 4),
            "mean_prob_labelled": round(float(mean_p[valid].mean()), 4),
            "mean_sigma_labelled": round(float(sigma[valid].mean()), 4),
            "scores": scores,
            "scores_norm": scores_norm,
        })
        logger.info(
            "%s (t1=%s): %d labelled px, water-frac %.3f, mean σ %.4f",
            entry["pair"], entry["t1"], int(valid.sum()),
            float(water[valid].mean()), float(sigma[valid].mean()),
        )

    # Primary: fixed-width conformal on the ensemble mean (same protocol
    # as the MC-dropout eval — comparable numbers).
    per_scene, q_pooled, pooled_cov = _loso_coverage(
        [s["scores"] for s in scenes], confidence_level,
    )
    # Secondary: σ-normalized adaptive conformal.
    per_scene_norm, q_pooled_norm, pooled_cov_norm = _loso_coverage(
        [s["scores_norm"] for s in scenes], confidence_level,
    )
    for i, s in enumerate(scenes):
        per_scene[i].update({
            "pair": s["pair"], "t1": s["t1"],
            "n_labelled_px": s["n_labelled_px"],
            "mean_sigma_labelled": s["mean_sigma_labelled"],
        })
        per_scene_norm[i].update({"pair": s["pair"], "t1": s["t1"]})

    coverages = [s["empirical_coverage"] for s in per_scene]
    gate_passed = all(
        abs(c - confidence_level) <= GATE_COVERAGE_TOL for c in coverages
    )
    coverages_norm = [s["empirical_coverage"] for s in per_scene_norm]
    gate_norm = all(
        abs(c - confidence_level) <= GATE_COVERAGE_TOL
        for c in coverages_norm
    )

    # One-sided deployment floor per variant (PRD §9.7.4, ratified
    # 2026-09-29): no scene under-covers beyond tolerance AND pooled
    # coverage reaches the floor, on ≥MIN_SCENES scenes.
    def _one_sided(covs: list[float], pooled: float) -> bool:
        return (
            len(scenes) >= MIN_SCENES
            and all(c >= confidence_level - GATE_COVERAGE_TOL for c in covs)
            and pooled >= confidence_level - GATE_COVERAGE_TOL
        )

    # Member disagreement sanity: mean σ on labelled px across scenes —
    # a degenerate ensemble (identical members) shows σ≈0 here.
    mean_sigma = float(np.mean([s["mean_sigma_labelled"] for s in scenes]))

    # Side-by-side with the MC-dropout result when its report exists.
    dropout_cmp = None
    if DROPOUT_REPORT.exists():
        try:
            dr = json.loads(DROPOUT_REPORT.read_text())
            dropout_cmp = {
                "report": DROPOUT_REPORT.name,
                "per_scene_coverage": [
                    s["empirical_coverage"] for s in dr.get("per_scene", [])
                ],
                "q_star_pooled": dr.get("conformal_quantile_pooled"),
                "gate_passed": dr.get("gate_passed"),
            }
        except (json.JSONDecodeError, OSError):
            pass

    report = {
        "method": "split_conformal_deep_ensemble_whole_scene_loso",
        "checkpoints": [Path(c).name for c in checkpoints],
        "n_members": len(engines),
        "member_training": (
            "lake_adapter_finetune --bag --seed <k> — bootstrap-resampled "
            "chips per member, identical recipe otherwise "
            "(dropout=0.1 native, 20 epochs, frozen encoder)"
        ),
        "member_forward": "deterministic eval-mode pass per member",
        "confidence_level": confidence_level,
        "fixed_width": {
            "conformal_quantile_pooled": round(q_pooled, 6),
            "pooled_coverage_on_calibration": round(pooled_cov, 4),
            "per_scene": per_scene,
            "gate_passed": gate_passed,
            "gate_passed_one_sided": _one_sided(coverages, pooled_cov),
        },
        "sigma_normalized": {
            "conformal_quantile_pooled": round(q_pooled_norm, 6),
            "pooled_coverage_on_calibration": round(pooled_cov_norm, 4),
            "per_scene": per_scene_norm,
            "gate_passed": gate_norm,
            "gate_passed_one_sided": _one_sided(coverages_norm, pooled_cov_norm),
            "note": (
                "adaptive score |p̄−y|/(σ+ε) — the deployed interval "
                "method (σ-normalized sidecar); evaluated under both "
                "tiers of the amended §9.7.4 gate"
            ),
        },
        "n_scenes": len(scenes),
        "min_scene_coverage": round(min(coverages), 4),
        "max_scene_coverage": round(max(coverages), 4),
        "mean_member_sigma_labelled": round(mean_sigma, 4),
        "ensemble_degenerate": bool(mean_sigma < 1e-3),
        "gate_passed": gate_passed,
        "gate_criterion": (
            f"per-scene LOSO coverage within ±{GATE_COVERAGE_TOL} of "
            f"nominal {confidence_level} on ≥{MIN_SCENES} held-out "
            "Imja-area scenes (DL_PRIMARY_ROADMAP Level 2.2, "
            "fixed-width variant — identical protocol to the MC-dropout "
            "evaluation)"
        ),
        "mc_dropout_comparison": dropout_cmp,
        "split": (
            "leave-one-scene-out — no scene contributes pixels to its "
            "own conformal quantile"
        ),
        "label_semantics": (
            "gold S2-SCL/analyst water masks sampled to the SAR grid; "
            "coverage is vs those labels on labelled pixels only"
        ),
        "caveats": [
            "Members share the frozen Kuro Siwo encoder and identical "
            "decoder init — diversity comes from bagging + seed, so "
            "member correlation is expected to be higher than a "
            "from-scratch ensemble.",
            "Labelled pixels are spatially correlated — per-scene "
            "coverage is the honest unit.",
            "No conformal sidecar written — an ensemble is not a "
            "single checkpoint; runtime wiring would need engine "
            "plumbing for a member set.",
        ],
        "seed": seed,
        "device": device,
        "elapsed_seconds": round(time.time() - t_start, 1),
    }

    out = out_path or REPORT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    logger.info(
        "Ensemble conformal %s (fixed-width): pooled q*=%.4f, "
        "per-scene coverage %s | σ-normalized %s: %s",
        "PASSED" if gate_passed else "FAILED",
        q_pooled, coverages,
        "PASSED" if gate_norm else "FAILED", coverages_norm,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True,
                    help="ensemble member checkpoints")
    ap.add_argument("--confidence-level", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu",
                    help="torch device (cpu|cuda) — recorded in the report")
    ap.add_argument("--out", type=Path, default=REPORT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    report = run_ensemble_conformal(
        checkpoints=args.checkpoints,
        confidence_level=args.confidence_level,
        seed=args.seed,
        out_path=args.out,
        device=args.device,
    )
    print(json.dumps({
        "gate_passed": report.get("gate_passed"),
        "fixed_width_per_scene": [
            s["empirical_coverage"]
            for s in report.get("fixed_width", {}).get("per_scene", [])
        ],
        "sigma_norm_per_scene": [
            s["empirical_coverage"]
            for s in report.get("sigma_normalized", {}).get("per_scene", [])
        ],
        "mean_member_sigma": report.get("mean_member_sigma_labelled"),
    }, indent=2))
    return 0 if report.get("gate_passed") else 1


if __name__ == "__main__":
    sys.exit(main())
