"""Label registry for Imja-area segmentation evaluation.

Maps SAR acquisition dates to label rasters by truth tier (gold / auto /
scl_merged / inventory) and records pair membership + allowed uses.

Design goals:
  * Single source of truth for which labels exist and what they mean.
  * Prevent accidental use of training labels for held-out evaluation.
  * Surface label gaps so the acquisition plan stays visible.
  * Drive the operational-primary evaluation harness.

See docs/spec/LABEL_ACQUISITION_PLAN.md for the human workflow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CHECKPOINTS_DIR = REPO_ROOT / "models" / "checkpoints"

# ---------------------------------------------------------------------------
# Static declarations: what labels *should* exist for a complete operational
# gate evaluation. Filenames follow the conventions in LABEL_ACQUISITION_PLAN.
# ---------------------------------------------------------------------------

# SAR date -> gold label GeoTIFF. Existing hand-verified pairs + new
# AI-assisted preliminary gold labels (shoulder/winter/monsoon_asc) that
# still require human QA before operational certification.
GOLD_LABELS: dict[str, Path] = {
    "20250525": PROCESSED_DIR / "imja_gold_label_20250528.tif",
    "20250606": PROCESSED_DIR / "imja_gold_label_20250610.tif",
    "20250618": PROCESSED_DIR / "imja_gold_label_20250625.tif",
    "20250630": PROCESSED_DIR / "imja_gold_label_20250707.tif",
    "20250712": PROCESSED_DIR / "imja_gold_label_20250707.tif",
    "20250724": PROCESSED_DIR / "imja_gold_label_20250730.tif",
    "20250805": PROCESSED_DIR / "imja_gold_label_20250730.tif",
    "20250817": PROCESSED_DIR / "imja_gold_label_20250819.tif",
    "20250829": PROCESSED_DIR / "imja_gold_label_20250903.tif",
    "20250910": PROCESSED_DIR / "imja_gold_label_20250905.tif",
    "20250922": PROCESSED_DIR / "imja_gold_label_20250925.tif",
    "20251109": PROCESSED_DIR / "imja_gold_label_20251112.tif",
    "20251121": PROCESSED_DIR / "imja_gold_label_20251122.tif",
    "20260108": PROCESSED_DIR / "imja_gold_label_20260101.tif",
    "20260120": PROCESSED_DIR / "imja_gold_label_20260121.tif",
    "20260726": PROCESSED_DIR / "imja_gold_label_20260725.tif",
    "20260811": PROCESSED_DIR / "imja_gold_label_20260811.tif",
    "20260819": PROCESSED_DIR / "imja_gold_label_20260824.tif",
    "20260912": PROCESSED_DIR / "imja_gold_label_20260908.tif",
    "20260916": PROCESSED_DIR / "imja_gold_label_20260918.tif",
    # --- 2024 monsoon chain (inter-annual evidence; S2 labels QA'd
    # 2026-09-29 — see PAIRS notes; early-season dates were still
    # ice-covered so their labels are ice-gated) ---
    "20240530": PROCESSED_DIR / "imja_gold_label_20240526.tif",
    "20240611": PROCESSED_DIR / "imja_gold_label_20240610.tif",
    "20240717": PROCESSED_DIR / "imja_gold_label_20240715.tif",
    "20240729": PROCESSED_DIR / "imja_gold_label_20240730.tif",
    "20240903": PROCESSED_DIR / "imja_gold_label_20240908.tif",
    "20240915": PROCESSED_DIR / "imja_gold_label_20240913.tif",
    "20240927": PROCESSED_DIR / "imja_gold_label_20240923.tif",
}

# SAR date -> auto-candidate label (unverified, tier 2). Dates that have
# since received a gold label stay listed here as provenance — the gold
# tier wins in ``list_labels``.
AUTO_LABELS: dict[str, Path] = {
    "20260726": PROCESSED_DIR / "imja_autolabel_20260725.tif",
    "20260807": PROCESSED_DIR / "imja_autolabel_20260811.tif",
}

# SAR date -> merged SCL-water label (tier 2–3)
SCL_LABELS: dict[str, Path] = {
    "20251121": PROCESSED_DIR / "s2_water_label_for_20251121.tif",
    "20260726": PROCESSED_DIR / "s2_water_label_for_20260726.tif",
    "20260807": PROCESSED_DIR / "s2_water_label_for_20260807.tif",
    "20260811": PROCESSED_DIR / "s2_water_label_for_20260811.tif",
    "20260819": PROCESSED_DIR / "s2_water_label_for_20260819.tif",
    "20260912": PROCESSED_DIR / "s2_water_label_for_20260912.tif",
}

# Pairs ordered by priority for operational gate evaluation.
# `allowed_uses` controls whether a pair may be used for evaluation
# (`eval`) or only for training/inspection (`train`, `qualitative`).
PAIRS: dict[str, dict[str, Any]] = {
    "monsoon_2025_desc": {
        "t0": "20250829",
        "t1": "20250910",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": -1,
        "notes": (
            "Independent-year (2025) monsoon descending pair. Strong "
            "evidence for operational gate — different year from the "
            "adapter training data."
        ),
    },
    "monsoon_2025_desc2": {
        "t0": "20250829",
        "t1": "20250922",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": -1,
        "notes": (
            "Second 2025 monsoon descending pair (24-day interval). "
            "Shares 08-29 with monsoon_2025_desc but tests a different "
            "pre/post combination — the model predictions are independent."
        ),
    },
    "unfrozen_desc": {
        "t0": "20260819",
        "t1": "20260912",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 0,
        "notes": (
            "Gold-labelled held-out pair used for the ADR-014 advisory "
            "promotion. Can certify operational gate if a second "
            "independent unfrozen pair also passes."
        ),
    },
    "unfrozen_desc2": {
        "t0": "20260726",
        "t1": "20260807",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Closest unfrozen-season pair to the adapter training data; "
            "gold labels needed to detect overfit. Auto labels exist."
        ),
    },
    "monsoon_2025_desc3": {
        "t0": "20250817",
        "t1": "20250829",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Third 2025 monsoon descending pair, registered 2026-09-24 "
            "to enlarge the conformal scene set (t1=08-29 gold via S2 "
            "09-03, +5d). t0=08-17 gold-labelled 2026-09-24 from S2 "
            "08-19 (+2d; ~60% of the lake cloud-unlabelled — honest "
            "coverage) — now gold-complete for the operational gate."
        ),
    },
    "unfrozen_desc3": {
        "t0": "20260726",
        "t1": "20260819",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "2026 monsoon descending pair, registered 2026-09-24 to "
            "enlarge the conformal scene set (t1=08-19 gold via S2 "
            "08-24, +5d). t0=07-26 gold-labelled 2026-09-24 from S2 "
            "07-25 (-1d; NDWI thr lowered to 0.10 — thin haze suppressed "
            "the central-basin signal) — now gold-complete. Caveat: "
            "07-26 was a multidate-adapter training t1; it enters here "
            "only as the pre-image channel while the eval target "
            "(08-19 state) was held out."
        ),
    },
    "monsoon_2025_desc4": {
        "t0": "20250525",
        "t1": "20250606",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-monsoon 2025 pair (SAR downloaded 2026-09-24). t1 "
            "label candidate from S2 2025-06-10 (tile cloud 0.3%). "
            "Early-June surface state unverified — the label QA decides "
            "whether the lake was liquid."
        ),
    },
    "monsoon_2025_desc5": {
        "t0": "20250606",
        "t1": "20250618",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Mid-June 2025 pair (SAR downloaded 2026-09-24). t1 label "
            "candidate from S2 2025-06-25 (+7d, tile cloud 25% — "
            "marginal; QA decides)."
        ),
    },
    "monsoon_2025_desc6": {
        "t0": "20250618",
        "t1": "20250630",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Late-June 2025 pair (SAR downloaded 2026-09-24). t1 label "
            "candidate from S2 2025-07-07 (+7d, tile cloud 1.4%)."
        ),
    },
    "monsoon_2025_desc7": {
        "t0": "20250630",
        "t1": "20250712",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-July 2025 pair (SAR downloaded 2026-09-24). t1 label "
            "candidate from S2 2025-07-07 (-5d, tile cloud 1.4%); the "
            "same scene can serve t0 of this pair — candidate for a "
            "second fully-new gold-complete pair."
        ),
    },
    "monsoon_2025_desc8": {
        "t0": "20250712",
        "t1": "20250724",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Late-July 2025 pair (SAR downloaded 2026-09-24). t1 "
            "GOLD via the shared S2 2025-07-30 RVL label (+6d): "
            "28.5% ROI-labelled over the visible lake band. Closer "
            "candidates QA'd and rejected 2026-09-28 — S2 07-20 RVL "
            "1.9% ROI-labelled, S2C 07-25 RVL 4.2% with 0 water px "
            "(78-79% SCL 9 cirrus/cloud over the ROI both days)."
        ),
    },
    "monsoon_2025_desc9": {
        "t0": "20250724",
        "t1": "20250805",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-August 2025 pair (SAR downloaded 2026-09-24). t1 "
            "GOLD via S2 2025-07-30 RVL (-6d): 28.5% ROI-labelled, "
            "9002 water px all inside inventory+150m; S2C 08-04 ROI "
            "98.2% cloud — rejected."
        ),
    },
    "monsoon_2025_desc10": {
        "t0": "20250805",
        "t1": "20250817",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Mid-August 2025 pair closing the gap to the existing "
            "archive (t1=08-17 already gold via S2 08-19). t0=08-05 "
            "label prospects poor (nearest S2 >45% cloud) — likely "
            "conformal-only unless a label is found. NOTE: the 08-05 "
            "GRD product is framed ~185 rows lower along-track (Imja at "
            "row 1140 vs 955); the calibrated cache was re-registered "
            "2026-09-24 by shifting data/GCPs −185 rows onto the common "
            "1674x2553 grid — its bottom ~185 rows are NaN (no coverage)."
        ),
    },
    "early_desc": {
        "t0": "20260702",
        "t1": "20260714",
        "season": "unfrozen",
        "allowed_uses": ["train", "qualitative"],
        "priority": 2,
        "notes": (
            "Adapter training pair — disallowed for operational gate "
            "evaluation. Gold labels useful for diagnosing training bias."
        ),
    },
    # --- 2024 monsoon season (second basin-year; inter-annual evidence) ---
    # Consecutive orbit-121 descending chain downloaded 2026-09-28/29. The
    # whole 2025–26 conformal/gate evidence is one basin-year; this chain
    # tests whether the promoted checkpoint's calibration generalises
    # across seasons. IMPORTANT INTER-ANNUAL FINDING (S2 SCL QA
    # 2026-09-29): the 2024 melt ran later than 2025 — the inventory
    # polygon was 86% snow/ice on 2024-06-10 and 25% on 05-26 (2025 was
    # liquid by 05-28). desc/desc2 carry frozen-shoulder surfaces and are
    # probes, not gate scenes.
    "monsoon_2024_desc": {
        "t0": "20240530",
        "t1": "20240611",
        "season": "frozen_shoulder",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-June 2024 pair — FROZEN surface. t0 gold via S2 "
            "2024-05-26 RVL (-4d, ice-gated: 10.8% ROI, 881 water px); "
            "t1 gold via S2 2024-06-10 RVL (-1d, ice-gated: 86% SCL-11 "
            "snow/ice inside the inventory polygon -> ~0 liquid water). "
            "Both dates outside the liquid-water scope; diagnostic "
            "probe only."
        ),
    },
    "monsoon_2024_desc2": {
        "t0": "20240611",
        "t1": "20240623",
        "season": "frozen_shoulder",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Mid-June 2024 pair. t0 frozen label exists (S2 06-10). "
            "t1=06-23 likely still ice-covered (13d after the 86%-ice "
            "observation) and unlabelled — all S2 ±7d windows >90% "
            "tile cloud."
        ),
    },
    "monsoon_2024_desc3": {
        "t0": "20240623",
        "t1": "20240705",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-July 2024 pair. Surface state at t1 unverified — "
            "between the confirmed-frozen 06-10 scene and confirmed-"
            "liquid 07-15; all S2 ±7d windows ≥97% tile cloud so no "
            "label can be built."
        ),
    },
    "monsoon_2024_desc4": {
        "t0": "20240705",
        "t1": "20240717",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Mid-July 2024 pair. t1 GOLD via S2 2024-07-15 RVL (-2d): "
            "liquid surface (SCL in-polygon 39% water / 0.9% ice), "
            "17.3% ROI labelled, 6658 water px all inside "
            "inventory+150m. t0=07-05 unlabelled — conformal-only."
        ),
    },
    "monsoon_2024_desc5": {
        "t0": "20240717",
        "t1": "20240729",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Late-July 2024 pair. t1 GOLD via S2 2024-07-30 RVL (+1d): "
            "liquid, thin coverage (10.3% ROI — west-end + east-tip "
            "slivers), 2313 water px inside inventory+150m. With the "
            "07-15 t0 label this pair is gold-complete. DIAGNOSIS "
            "2026-09-29 (sole in-scope operational-gate miss, IoU 0.14 "
            "/ P 0.50 @ tau=0.3 on 61 labelled px): NOT a 2024 domain "
            "gap — VV −19.1 dB over the inventory polygon is "
            "in-distribution (darker than passing desc4/desc8), and "
            "same-year siblings pass. The VV dark band on 07-29 is "
            "spatially thinner — the lake was still filling after the "
            "~2-week-late 2024 melt — and the model's mean_p tracks the "
            "narrower signature proportionally (polygon mean_p 0.37 vs "
            "desc9's 0.67). Metric-fragile scene: 18 labelled water px "
            "all on shoreline slivers where p sits near tau; glacier "
            "FP 0%. Also the conformal under-coverer (0.787 fixed-width) "
            "— and its mean σ is LOW (0.109), so MC σ does not flag "
            "confident boundary-placement imprecision; known limitation."
        ),
    },
    "monsoon_2024_desc6": {
        "t0": "20240729",
        "t1": "20240810",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-August 2024 pair. t0 labelled (S2 07-30); t1=08-10 "
            "unlabelled — S2 08-09 (91%) / 08-04 (86%) / 08-14 (96%)."
        ),
    },
    "monsoon_2024_desc7": {
        "t0": "20240810",
        "t1": "20240822",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Late-August 2024 pair. t1 unlabellable — S2 2024-08-24 "
            "RVL checked directly 2026-09-29: 92.8% SCL-9 over the ROI, "
            "0.1% labelled. Tile-cloud estimate (73%) understated ROI "
            "cloud."
        ),
    },
    "monsoon_2024_desc8": {
        "t0": "20240822",
        "t1": "20240903",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Early-September 2024 pair. t1 GOLD via S2 2024-09-08 RVL "
            "(+5d): clean scene, 38.6% ROI labelled, SCL in-polygon "
            "85.6% water — unambiguous liquid; 14428 water px. "
            "t0=08-22 unlabelled — conformal-only."
        ),
    },
    "monsoon_2024_desc9": {
        "t0": "20240903",
        "t1": "20240915",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Mid-September 2024 pair. t0 gold via S2 09-08 (+5d); t1 "
            "GOLD via S2 09-13 RVL (-2d): liquid (SCL in-polygon 58% "
            "water / 2.9% ice), 23.8% ROI labelled, 9639 water px all "
            "inside inventory+150m. Backup on disk: S2 09-18 RVL "
            "(+3d, 19% tile cloud) — unused. Gold-complete."
        ),
    },
    "monsoon_2024_desc10": {
        "t0": "20240915",
        "t1": "20240927",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 1,
        "notes": (
            "Late-September 2024 pair. t0 gold via S2 09-13 (-2d); "
            "t1 GOLD via S2 09-23 RVL (-4d): cleanest 2024 label — "
            "SCL in-polygon 86.9% water / ~0% cloud, 40.3% ROI "
            "labelled, 14881 water px all inside inventory+150m. "
            "Gold-complete."
        ),
    },
    "shoulder": {
        "t0": "20251109",
        "t1": "20251121",
        "season": "frozen_shoulder",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 3,
        "notes": (
            "Cold-season pair with partially ice-covered lake. NDWI-based "
            "labels overestimate liquid water; treat as glacier-FP stress "
            "test, not water-extent gate."
        ),
    },
    "monsoon_asc": {
        "t0": "20260811",
        "t1": "20260916",
        "season": "unfrozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 4,
        "notes": (
            "Different pass geometry (ascending), unfrozen season. Gold "
            "labels exist but t1 has ~35% cloud cover over AOI."
        ),
    },
    "winter": {
        "t0": "20260108",
        "t1": "20260120",
        "season": "frozen",
        "allowed_uses": ["eval", "qualitative"],
        "priority": 5,
        "notes": (
            "Deep-winter frozen lake — no liquid water. Label should be "
            "near-zero water; evaluated for glacier-FP control only."
        ),
    },
}


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------

def _sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def _load_sidecar(path: Path) -> dict[str, Any] | None:
    sc = _sidecar(path)
    try:
        return json.loads(sc.read_text())
    except Exception:
        return None


def list_labels() -> dict[str, dict[str, Any]]:
    """Return every declared label keyed by SAR date, with disk status."""
    out: dict[str, dict[str, Any]] = {}

    def _add(date: str, tier: str, path: Path) -> None:
        exists = path.exists()
        sidecar = _load_sidecar(path) if exists else None
        out[date] = {
            "sar_date": date,
            "tier": tier,
            "path": str(path),
            "exists": exists,
            "sidecar": sidecar,
            "cloud_marginal": bool(
                sidecar and sidecar.get("cloud_marginal", False)
            ),
            "offset_days": sidecar.get("offset_days") if sidecar else None,
            "analyst": sidecar.get("analyst") if sidecar else None,
            "annotated_at": sidecar.get("annotated_at") if sidecar else None,
        }

    for date, path in GOLD_LABELS.items():
        _add(date, "gold", path)
    for date, path in AUTO_LABELS.items():
        # Only add auto if no gold label exists for the date
        if date not in out:
            _add(date, "auto", path)
    for date, path in SCL_LABELS.items():
        # Only add SCL if no higher-tier label exists for the date
        if date not in out:
            _add(date, "scl_merged", path)

    return out


def best_label_for_date(date: str) -> dict[str, Any] | None:
    """Highest-tier existing label for a SAR date, or None."""
    labels = list_labels()
    rec = labels.get(date)
    if rec is None or not rec["exists"]:
        return None
    return rec


def eval_eligible_pairs(use: str = "eval") -> list[dict[str, Any]]:
    """Pairs that may be used for the requested purpose and have labels.

    For ``use='eval'`` (the operational gate), a pair is eligible only if:
      - ``eval`` is in its allowed_uses, AND
      - both t0 and t1 have at least an existing label of any tier.
    A pair without gold labels on both dates is flagged as ``gold_incomplete``.
    """
    labels = list_labels()
    eligible: list[dict[str, Any]] = []
    for name, meta in sorted(PAIRS.items(), key=lambda kv: kv[1]["priority"]):
        if use not in meta.get("allowed_uses", []):
            continue
        t0 = labels.get(meta["t0"])
        t1 = labels.get(meta["t1"])
        t0_ok = t0 is not None and t0["exists"]
        t1_ok = t1 is not None and t1["exists"]
        t0_gold = t0_ok and t0["tier"] == "gold"
        t1_gold = t1_ok and t1["tier"] == "gold"
        entry = {
            "pair": name,
            **meta,
            "t0_label": t0,
            "t1_label": t1,
            "has_any_label": t0_ok and t1_ok,
            "gold_complete": t0_gold and t1_gold,
            "gold_incomplete": (t0_ok and t1_ok) and not (t0_gold and t1_gold),
        }
        if t0_ok and t1_ok:
            eligible.append(entry)
    return eligible


def operational_gate_status() -> dict[str, Any]:
    """Summary of whether the operational gate can currently be attempted."""
    eval_pairs = eval_eligible_pairs("eval")
    gold_complete = [p for p in eval_pairs if p["gold_complete"]]
    incomplete = [p for p in eval_pairs if p["gold_incomplete"]]
    missing = [name for name, meta in PAIRS.items() if name not in {p["pair"] for p in eval_pairs}]

    return {
        "gate": (
            "operational_primary: sar_segmentation_expansion "
            "(IoU ≥ 0.60, P ≥ 0.84, glacier-FP < 5% on ≥2 held-out pairs)"
        ),
        "operational_scope": "monsoon window Jun-Sep, descending, unfrozen "
                             "(siren/scope.py) — out-of-scope pairs are "
                             "documented probes, never gating",
        "can_attempt_gate": len(gold_complete) >= 2,
        "gold_complete_pairs": [p["pair"] for p in gold_complete],
        "gold_incomplete_pairs": [
            {"pair": p["pair"], "tiers": (p["t0_label"]["tier"], p["t1_label"]["tier"])}
            for p in incomplete
        ],
        "missing_pairs": missing,
        "next_action": (
            "Acquire gold labels for: " + ", ".join(
                p["pair"] for p in incomplete
            )
            if incomplete else "Run operational gate evaluation."
        ),
    }


def registry_report() -> dict[str, Any]:
    """Human-readable JSON report of label status across all pairs."""
    labels = list_labels()
    return {
        "labels_by_date": labels,
        "pairs": {
            name: {
                "t0": meta["t0"],
                "t1": meta["t1"],
                "priority": meta["priority"],
                "allowed_uses": meta["allowed_uses"],
                "t0_label": labels.get(meta["t0"]),
                "t1_label": labels.get(meta["t1"]),
            }
            for name, meta in PAIRS.items()
        },
        "operational_gate": operational_gate_status(),
    }


def write_registry_report(path: Path | str | None = None) -> Path:
    """Persist the registry report to disk (default: models/checkpoints)."""
    out = Path(path) if path else CHECKPOINTS_DIR / "label_registry_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(registry_report(), indent=2, default=str))
    return out
