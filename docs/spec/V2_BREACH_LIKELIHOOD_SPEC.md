# SIREN v2.0 — Breach Likelihood System Spec

**Version:** 1.0 (2026-10-10)
**Status:** PROPOSED — ready for Engineer implementation
**Companion to:** `PRD.md` v5.1, `DL_PRIMARY_ROADMAP.md`, `BUILD_ROADMAP.md`, `AGENTS.md`
**Supersedes (scope-wise):** DL-primary ladder Levels 3–7 → moved to `FUTURE_RESEARCH.md` (data-blocked; see §9)

---

## 1. Goal

One question, one score: **will this lake breach and cause a flood?**

v2.0 composes the three already-promoted, already-gate-passed models into a single
`breach_likelihood` product — screened across the full Himalayan lake inventory,
validated once by a hindcast over the 230-event corpus, then tagged `v2.0`.

**What v2.0 is:** a calibrated, explainable, batch-capable breach-risk product built
entirely from components that exist in the repo today.

**What v2.0 is not:** a new model, a new training run, or a live acquisition service
(§9). No new neural architecture. No retraining.

---

## 2. Architecture

```text
Tier A — SCREEN (all mapped lakes, static)
  susceptibility (XGBoost + isotonic)  →  p_static ∈ [0,1]
Tier B — TRIGGER (any lake with POWER weather, 1981+)
  dynamic_escalation (XGBoost + Platt) →  p_dynamic ∈ [0,1]
        ↓
  COMPOSITION (existing odds-update, formalized)
  p_posterior = odds_update(p_static, p_dynamic)          ← combine_with_static()
Tier C — EVIDENCE (certified scope only: Imja vicinity, descending, monsoon)
  WaterResUNet 6-ch + MC Dropout + σ-conformal
  → expansion_pct + expansion_pct_ci90 + trend_uncertain
        ↓
  breach_likelihood + reasons + scope label → review → human gate → dispatch → audit
```

**Division of labor (design invariant):**

- **Probability** comes from the two calibrated judgment models (A × B). Both emit
  probabilities whose calibration is verified (isotonic/Platt sidecars, Brier gates).
- **Perception (Tier C) is evidence, not probability.** There is no calibrated
  P(breach | expansion%) model, and manufacturing one would violate the project's own
  anti-patterns (DL_PRIMARY_ROADMAP §12). SAR expansion therefore (a) enters the
  `reasons` array, (b) can flag `trend_uncertain`, and (c) may contribute a bounded
  evidence bonus **only if the hindcast ablation (§7.3) earns it**.
- **Severity stays deterministic-authoritative.** `classify_severity` is unchanged;
  the severity-mapping gate failed (recall 0.26 @ 10% FAR) and is not retried in v2.0.

---

## 3. The composition contract

### 3.1 Typed interface

New module: `backend/siren/risk/breach_likelihood.py`

```python
from dataclasses import dataclass
from typing import Literal

Scope = Literal["in_scope", "out_of_scope_window", "out_of_scope_orbit",
                "out_of_scope_lake", "no_sar_coverage"]

@datafrozen
class SarEvidence:
    """Tier C output. All fields optional — absence is honest, never imputed."""
    expansion_pct: float | None = None          # neural Δp, lake-vicinity / baseline
    ci90_low: float | None = None               # σ-conformal interval (floor-verified)
    ci90_high: float | None = None
    trend_uncertain: bool = False               # CI90 includes zero
    scope: Scope = "no_sar_coverage"            # from siren.scope.scope_for_date
    source: Literal["neural_primary", "deterministic_fallback"] = "deterministic_fallback"

@dataclass
class BreachLikelihood:
    lake_id: str
    p_static: float | None                      # Tier A (None = lake not in model domain)
    p_dynamic: float | None                     # Tier B (None = no weather coverage)
    p_posterior: float | None                   # odds-update(A, B); None if either missing
    evidence_bonus: float                       # 0.0 unless §7.3 ablation promotes it
    breach_likelihood: float | None             # final score; None if p_posterior is None
    degraded: bool                              # True if any input missing/degraded
    missing_inputs: list[str]                   # e.g. ["p_dynamic: no POWER coverage"]
    scope: Scope
    reasons: list[str]                          # ≥3 entries when breach_likelihood ≥ 0.5
    method: str                                 # e.g. "breach_likelihood_v1"

def compose(
    p_static: float | None,
    p_dynamic: float | None,
    sar: SarEvidence,
    base_rate: float,                           # from escalation calibrator sidecar
) -> BreachLikelihood: ...
```

### 3.2 Composition formula (v1 — frozen for the hindcast)

Reuses `DynamicEscalationScorer.combine_with_static()` math verbatim (odds-update,
eps=1e-4 clipping) — promoted to a standalone pure function so the batch runner and
the runtime share one implementation:

```text
lr          = (p_dynamic / (1 - p_dynamic)) / (base_rate / (1 - base_rate))
post_odds   = (p_static / (1 - p_static)) * lr
p_posterior = post_odds / (1 + post_odds)

evidence_bonus (v1 = 0.0; candidate for §7.3 ablation):
  w_e * 1[ci90_high > 0 and ci90_low > 0] * min(expansion_pct / 40, 1)
  # fires only when the CI excludes zero AND expansion is positive
  # 40% expansion = the deterministic critical-tier reference (PRD §9.5)
  # w_e starts at 0.10; promoted only if the ablation improves recall @ 10% FAR
  # without degrading Brier beyond +0.01

breach_likelihood = clip(p_posterior + evidence_bonus, 0, 1)
```

**Degradation rules (fail-closed, matching house style):**

- `p_static` missing → `breach_likelihood = None`, `degraded=True`, reason states why.
  Never substitute a prior from lake type, area bin, or any imputation.
- `p_dynamic` missing (no POWER coverage for date) → same: `None`, never fabricated
  (matches `score_imja_observation`'s existing `is_available=False` contract).
- Tier C out of certified scope → `SarEvidence(scope=...)` records why; the score is
  still emitted from A × B alone (this is the multi-lake path).
- `SIREN_ML_DEMOTE` semantics carry over: demoting a component drops its input to
  `None` → score degrades visibly rather than silently falling back to a weaker mix.

### 3.3 Reasons (Hard Rule 5)

`reasons` assembled from the component outputs, in fixed order:

1. Susceptibility: top SHAP contribution + percentile statement (from
   `SusceptibilityResult.reasons`).
2. Escalation: `p_dynamic` + top weather driver (from `feature_contributions`).
3. Composition: `likelihood_ratio` + `base_rate` statement.
4. SAR (when present): `expansion_pct` + CI90 + `trend_uncertain` flag, or the
   scope note when out of scope.
5. Degraded inputs listed explicitly.

≥3 entries whenever `breach_likelihood ≥ 0.5` — enforced by unit test.

---

## 4. Module map (who owns what)

| Concern | File | Status |
|---|---|---|
| Tier A scorer | `risk/susceptibility.py` (`SusceptibilityScorer`) | exists |
| Tier B scorer | `risk/dynamic_escalation.py` (`DynamicEscalationScorer`) | exists |
| Odds-update math | `dynamic_escalation.py::combine_with_static` | exists → extract to pure fn |
| **Composition** | `risk/breach_likelihood.py` (`compose`) | **new** |
| Tier C evidence | `pipeline.py` change_stats + `ml/engine.py` | exists |
| Scope declaration | `siren/scope.py` | exists |
| Promotion/demotion | `ml/promotion.py` | exists |
| **Batch runner** | `ml/screen_inventory.py` | **new** |
| **Hindcast eval** | `ml/hindcast_breach_likelihood.py` | **new** |
| API surface | `api/` (one endpoint, §6) | **new (small)** |

---

## 5. Work items

### 5.1 `risk/breach_likelihood.py` — composition module

- Pure `compose()` per §3; no I/O, no model loading (inputs passed in).
- Extract the odds-update from `combine_with_static` into a shared pure function;
  `combine_with_static` delegates to it (no behavior change — existing tests green).
- Unit tests: full inputs, each missing-input case, clipping, demotion propagation,
  ≥3-reasons rule, determinism (same inputs → identical output, Hard Rule 6).

**Done when:** `pytest tests/test_breach_likelihood.py` green; existing
dynamic-escalation tests unchanged and green.

### 5.2 `ml/screen_inventory.py` — batch runner

- Input: the ICIMOD-derived lake inventory used by susceptibility training
  (Engineer: confirm exact path/features from `ml/train_susceptibility_spatial.py` —
  the inventory source is the one input not yet pinned; do NOT invent a new lake set).
- Stage 1: score every lake → `p_static` (Tier A).
- Stage 2: for the top-N (default N=100, CLI flag) lakes with POWER-era coverage,
  fetch/compute trailing-30d features → `p_dynamic` (Tier B). Reuse
  `dataset_dynamic_escalation._window_features` + the POWER fetcher; cache per lake.
- Stage 3: `compose()` → ranked watchlist.
- Output (committed artifact): `data/assets/breach_watchlist.json` + GeoJSON for
  MapView. Schema = `BreachLikelihood` records + `generated_at` + code version.
- Offline rule: if the network is unavailable, Stage 2 skips cleanly and the
  watchlist ships with `p_dynamic=None` entries marked degraded (Hard Rule 2 —
  runtime never fetches; this is a bonus script per AGENTS.md).

**Done when:** watchlist artifact committed; Imja appears at a rank consistent with
its known 99.8th-pct susceptibility; script is re-runnable and deterministic.

### 5.3 `ml/hindcast_breach_likelihood.py` — the one validation report

- Corpus: the existing 887-window dataset (`dynamic_escalation_train.parquet`) —
  230 dated events + stable-lake + within-lake negatives, same spatio-temporal
  folds as the Tier-2 gate. No new labels.
- For each window: compute `p_static` (lake-level, out-of-fold), `p_dynamic`
  (out-of-fold), compose, evaluate.
- Deliverables in one report (`models/checkpoints/breach_likelihood_hindcast.json`):
  1. **Declared operating point** — chosen threshold with its (recall, FAR) stated
     up front; the score is a ranking tool, and the dial is set deliberately.
  2. **Ablation:** A-only vs A×B vs A×B+SAR-bonus (SAR term only where windows have
     expansion evidence; expected to be sparse — report coverage honestly).
  3. Brier + AUC per variant on identical folds.
  4. Per-event table for the misses (which events, why — e.g. landslide-triggered
     South Lhonak-type events are expected misses; count them explicitly).
- **Promotion rule for `evidence_bonus`:** promote w_e > 0 only if the ablation
  improves recall @ 10% FAR with Brier degradation ≤ +0.01. Otherwise w_e stays 0.0
  and Tier C remains reasons-only. This decision is recorded in the report, not in
  prose.

**Done when:** report committed; the declared operating point appears in the spec
appendix below; misses table reviewed.

### 5.4 API + docs + tag

- `GET /breach-likelihood/{lake_id}` → `BreachLikelihood` (Pydantic model mirroring
  §3.1). Read-only; no dispatch path changes.
- PRD delta → v6.0: §1 goal restated as breach likelihood; §9.5 gains the
  composition formula; DL ladder Levels 3–7 moved to `FUTURE_RESEARCH.md`.
- Tag `v2.0` after the full suite (971 tests) is green and the DoD chain
  (baseline → observations → review card → ≤250-byte dispatch → audit chain) is
  re-verified.

---

## 6. API contract

```yaml
GET /breach-likelihood/{lake_id}:
  response:
    lake_id: string
    p_static: float|null
    p_dynamic: float|null
    p_posterior: float|null
    evidence_bonus: float
    breach_likelihood: float|null
    degraded: boolean
    missing_inputs: string[]
    scope: Scope
    reasons: string[]
    method: string
  errors: 404 unknown lake; 200 with breach_likelihood=null + missing_inputs when
          inputs are unavailable (never a fabricated number)
```

---

## 7. Evaluation summary (what "validated" means for v2.0)

| Claim | Evidence artifact |
|---|---|
| Tier A ranks dangerous lakes | `pdgl_external_validation.json` (Imja 99.8th pct OOS) |
| Tier B detects dangerous moments | `dynamic_escalation_eval_report.json` (AUC 0.838 / Brier 0.143) |
| Tier C measures real change | operational gate reports + `imja_scene_conformal_sigma_eval.json` |
| **Composed product works** | **`breach_likelihood_hindcast.json` (new — §5.3)** |

The hindcast is the only new evidence v2.0 requires. Everything else is already on
disk with committed reports.

---

## 8. Hard rules — unchanged and re-stated

1. Human gate: `breach_likelihood` ranks and explains; only a recorded `confirm`
   dispatches.
2. Offline demo: runtime never fetches; batch runner is a bonus script.
3. Explainability: reasons array per §3.3, ≥3 on elevated+.
4. Reproducibility: `compose()` is pure; watchlist records code version + inputs.
5. Deterministic fallback: every ML input has a labeled cross-check; demotion is
   runtime-reversible.
6. Scope discipline: out-of-scope SAR observations are annotated, not unsupported.

---

## 9. Future scope (explicitly NOT v2.0)

### 9.1 Live data feeding — the Live Service Transition Roadmap

Unchanged from `BUILD_ROADMAP.md` Live Phases 1–6: job-ledgered acquisition
(S1 + POWER) → hosted persistence (PostgreSQL/S3, OIDC) → automatic runs on new
observations → 30-day shadow op → authority-supervised pilot. The pipeline already
accepts live-registered observations (blocker resolved 2026-09-07). **Sequencing
rationale: automate the feeding only after the composed score is validated (§5.3) —
automating an unvalidated score produces wrong answers faster.**

### 9.2 DL-primary ladder Levels 3–7 → `FUTURE_RESEARCH.md`

| Level | Verdict | Blocking condition |
|---|---|---|
| 3 neural bathymetry | closed (negative) | Huggel wins at n=20; needs dense soundings |
| 4 latent FNO | parked | 500+ real GeoClaw simulations |
| 5 SAR+optical fusion | parked | discriminator with lake-vs-glacier AUC ≥ 0.75 + clear pairs |
| 6 learned risk fusion severity | closed (negative) | recall 0.26 @ 10% FAR < 0.50 bar |
| 7 certification | deferred | follows Levels 1–6 + operational partner |

### 9.3 Certified-scope expansion (multi-lake SAR, ascending, shoulder seasons)

Requires multi-lake gold labels + region-wide DEM + ascending training data.
South Lhonak probe (IoU 0.028) is the standing evidence that the current checkpoint
does not transfer. Not attempted in v2.0.

---

## 10. Open items — RESOLVED (2026-10-10, verified against code)

1. **Inventory path — RESOLVED.** The screening universe is
   `data/datasets/glacial_lake_2022-2024/Glacial_Lake_2022.shp` (ICIMOD HMA
   inventory, 31,698 lakes) — the same source `train_susceptibility_spatial.py`
   consumes (`ICIMOD_SHP`, line 79). The batch runner MUST import the feature
   builders from `train_susceptibility_spatial.py` (HMAGLOFDB loader, ICIMOD
   loader, feature assembly) — no re-derivation. Positives/labels come from
   HMAGLOFDB; screening scores every ICIMOD lake.
2. **Out-of-fold p_static — RESOLVED (re-derive, don't persist).** The training
   script computes OOF predictions in-memory but does not save them
   (`train_susceptibility_spatial.py` line 631). The fold assignment is fully
   deterministic — spherical KMeans `random_state=seed`, `seed=42`,
   `n_blocks=5`, `n_init=10` — so the hindcast script re-runs the identical
   grouped-CV loop (imported from the training module) and captures OOF scores
   in the same pass. Do not add a new persistence format; determinism is the
   reproducibility guarantee (Hard Rule 6).
3. **POWER coverage — RESOLVED (no coverage map needed).** NASA POWER daily
   (MERRA-2) is global at ~0.5°×0.625° from 1981-01-01 to present
   (`ingest/imja_weather_power.py` line 32). Every inventory lake with lat/lon
   has coverage; the only constraint is fetch volume, which is why Stage 2
   escalates only the top-N lakes. Policy: `degraded` on fetch failure, never
   skip silently.

**Operating point default (pre-declared, adjustable after the hindcast):**
threshold at the **95th percentile of the stable-lake (negative) OOF composed
scores** → ~5% watchlist rate by construction. The hindcast report states the
resulting (recall, FAR) at this threshold and may recommend a different one;
the default stands unless the report justifies a change.

---

## Appendix A — Hindcast result (2026-10-23, `breach_likelihood_hindcast.json`)

**Ablation on identical OOF windows (n=887, all windows carry both OOF scores):**

| Variant | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|
| A-only (static susceptibility OOF) | 0.778 | 0.480 | 0.161 |
| B-only (dynamic escalation OOF + Platt) | 0.805 | 0.604 | **0.147** |
| **A×B (composed, odds-update)** | **0.814** | 0.600 | 0.154 |
| A×B+SAR bonus (w_e=0.10 candidate) | — | — | — |

- **Composition adds ranking value** (AUC 0.814 > 0.805 > 0.778) but **degrades
  calibration**: Brier 0.154 vs B-only 0.147 — the odds-update pushes scores to
  the extremes (isotonic-saturated p_static OOF), trading Brier for AUC. The
  composed score does NOT meet the <0.15 Brier gate its components pass
  individually; the product's claim is ranking, not calibrated probability.
- **SAR-bonus ablation is vacuous**: no historical window carries SAR expansion
  evidence (coverage 0) — the §5.3 promotion rule cannot be evaluated, so
  **w_e stays 0.0 and Tier C remains reasons-only** (recorded in the report's
  `evidence_bonus_decision`).
- **Declared operating point (default stands):** threshold **0.7899** (95th pct
  of the 657 negative OOF composed scores) → **recall 0.335, FAR 0.050** on the
  full corpus (77 tp / 33 fp / 153 fn / 624 tn). The report does NOT recommend a
  different dial; it flags era-sensitivity instead:
- **Post-2015 temporal view (n=286, the forecasting-honest subset):** A×B AUC
  0.763, and recall at the fixed threshold drops to **0.073** (FAR 0.028) — the
  threshold calibrated over all eras barely fires in the modern era. Any
  operational dial must be re-derived on the modern era by the product owner.
- **Misses (153 events below threshold):** drivers — 105 Unknown (HMAGLOFDB
  driver fields are sparse), 13 intense rainfall, 10 high temperatures,
  8 ice avalanche, 1 landslide, rest singletons. Landslide/ice-avalanche
  triggers (South Lhonak-type) are expected misses under the weather contract.
- **OOF protocol:** p_static — susceptibility grouped-CV re-run with OOF
  capture (corpus windows scored by the fold holding out their spatial block;
  cross-fitted isotonic; block refit asserted identical to the training
  assignment); p_dynamic — `_oof_probs` + deployed Platt sidecar (booster
  OOF, calibrator in-sample — recorded caveat).
