# SIREN — Future Research (data-blocked DL-primary ladder)

**Status:** Active record · **Created:** 2026-10-10 (per `V2_BREACH_LIKELIHOOD_SPEC.md` §9.2)
**Supersedes (scope-wise):** `DL_PRIMARY_ROADMAP.md` Levels 3–7 — those levels are
**data-blocked**, not code-blocked: every scaffold and gate exists; what is missing
is real labelled data. This file records the verdicts and the exact unblocking
condition for each, so nobody re-attempts them without the data in hand.

> **Rule of the road (DL_PRIMARY_ROADMAP §12):** do not train more architectures
> on insufficient data. Each item below reopens only when its blocking condition
> is met — acquiring the data is the task, not modelling around its absence.

---

## Level 3 — Neural bathymetry: CLOSED (negative)

**Verdict (2026-09-22):** Huggel stays operational. At n=20 densely-surveyed
lakes nothing beats the area-only formula:

| Method | Grouped-LOO MAPE |
|---|---:|
| Huggel formula | 75.6% (dense set) / **33.5% (Himalaya metadata subset)** |
| Fitted power-law regression | 82.1% |
| Terrain-feature ridge regression | 74.5% (a wash at n=20) |
| GPR residual over Huggel | 68.0% — value is its calibrated 0.93 interval, not accuracy |
| Neural `BathymetryUNet` (random init) | 676.4% |
| Neural + synthetic transfer pre-training | 328.8% |

**Gate:** <15% MAPE grouped-LOO. **Unblocking condition:** more *dense* surveyed
bathymetry (soundings/sonar) — the 323-entry global compilation has volumes but
no bed elevation; usable only for area→volume benchmarking. Candidate sources:
global compilation expansion (267 unique lakes), ICESat-2 bathymetric LiDAR,
stereophotogrammetry-derived depths.

**Artifacts:** `ml/bathymetry_benchmark.py`, `ml/bathymetry_terrain.py`,
`ml/bathymetry_residual.py`, `train_bathymetry.py --benchmark{,-metadata}`,
reports `models/checkpoints/bathymetry_*.json`.

---

## Level 4 — Latent-conditioned FNO: PARKED

**Verdict:** the dynamics surrogate cannot be trained honestly yet. Synthetic
parametric corridors are explicitly disqualified for operational claims (the
previous 12.3% MAPE result was invalidated on that ground).

**Gate:** MAPE ≤ 20% on ≥2/3 held-out real events, no event >30%; gradient flow
from FNO loss back to the segmentation encoder; scalar `V_breach` stays as the
labeled fallback.

**Unblocking condition:** 500+ GeoClaw (or equivalent) shallow-water simulation
outputs on real basin DEMs (South Lhonak / Imja) + ≥2 real documented events
with independent timing/depth data (South Lhonak 2023 + one other — Tsho Dig
1985 / Chamoli 2021 data feasibility unreviewed) + RTX-class GPU for training.

**Open question:** which second real event validates the FNO.

---

## Level 5 — Multi-modal SAR+optical fusion: PARKED

**Verdict:** optical indices do not separate the classes on the current data —
`ml/s2_spectral_eval.py` measured NDWI/MNDWI lake-vs-glacier AUC 0.18–0.29
(glacier reads *higher* MNDWI than the frozen lake); the only clear paired
scene is unpaired with S1, and the S1-paired scene is 72.7% cloud.

**Gate:** event-held-out IoU > 0.75 + Precision ≥ 0.85 on real paired
SAR+optical data, superior to the Level 1 SAR-only model.

**Unblocking condition:** a cloud-free paired S1+S2 acquisition (SCL clear
≥70%) over a liquid-water season + a non-index discriminator (SCL class, NDSI,
SWIR texture) reaching lake-vs-glacier AUC ≥ 0.75.

---

## Level 6 — Learned risk fusion severity: CLOSED (negative)

**Verdict (2026-09-22):** the fused event-probability contract is
advisory-primary (AUC 0.835 / Brier 0.142 — gate passed), but **severity
promotion failed**: substituting calibrated `p_fused` for `H` in the unchanged
`classify_severity` policy gives pooled recall 0.26 @ 10% FAR vs the declared
0.50 decision-usefulness bar. The score ranks well but lacks top-confidence
mass; the critical tier is unreachable in the eval (no SAR/OSM inputs exist
for historical windows). Deterministic `classify_severity` stays
authoritative.

**Unblocking condition:** a runtime shadow-agreement study (the eval's
unreachable critical tier requires live SAR + OSM inputs) or a score
recalibration that earns recall ≥ 0.50 @ 10% FAR on held-out events.

**Artifacts:** `ml/eval_severity_mapping.py` → `severity_mapping_eval_report.json`,
`ml/train_risk_fusion.py` → `risk_fusion_eval_report.json`.

---

## Level 2 remainder — conformal calibrated-bound status: DATA-BLOCKED

**Verdict (2026-10-23):** the σ-normalized interval is deployed advisory under
the ratified one-sided floor (zero under-coverage, n=17). The symmetric ±5%
promotion bar fails (15/17) and **both named fix families are exhausted**:

* σ-estimator alternatives — deep-ensemble σ fails even the floor at n=17;
* scene-conditional (Mondrian) quantiles — 8 pre-specified variants, none
  passes; `monsoon_2024_desc4` over-covers under every variant while its
  scene marginals are near-identical to in-band `monsoon_2024_desc9`
  (`ml/calibrate_uncertainty_scenes_mondrian.py` →
  `imja_scene_conformal_mondrian_eval.json`).

**Unblocking condition:** more in-scope gold scenes — the gate is knife-edge
at 61–250 labelled px/scene (1 px = 0.0045 coverage on a 221-px scene). The
difficulty signal that remains is label-derived (score mean/p90, r=−0.71/−0.83)
and unavailable at inference.

---

## Level 7 — System integration + operational certification: DEFERRED

Follows the ladder above and an operational partner. Remaining tasks:
end-to-end differentiable smoke test (7.1), neural provenance audit (7.2),
hosted acquisition service (7.3 — Live Phases 1–4), domain-reviewer sign-off
with a declared false-alarm budget (7.4 — **open question, human decision**),
PRD v6.0 "DL-primary certified" (7.5).

---

## Certified-scope expansion (multi-lake SAR, ascending, shoulder seasons)

South Lhonak 2023 real-event probe FAILED (IoU 0.028, 99.98% scene FPs) —
the certified scope is Imja-area only, a hard requirement. Expansion needs
multi-lake gold labels (~10–20 across 5–10 lakes to start), region-wide DEM
coverage (the SRTM tile covers only the Dudh Koshi AOI), and ascending-orbit
training data or a pass-invariant model. Frozen/shoulder seasons need a
thermal-state-aware product (C-band cannot see liquid water through ice).
