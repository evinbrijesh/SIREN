"""Breach likelihood composition — SIREN v2.0 (spec §3).

One question, one score: **will this lake breach and cause a flood?**

Composes the two calibrated judgment models into a single product:

    Tier A  susceptibility (XGBoost + isotonic)      -> p_static
    Tier B  dynamic_escalation (XGBoost + Platt)     -> p_dynamic
    compose()  odds-update(A, B) + bounded evidence bonus
             -> breach_likelihood + reasons

Design invariants (spec §2):

- **Probability comes from A x B only.** Tier C (SAR expansion) is
  evidence, not probability: it enters the ``reasons`` array, can flag
  ``trend_uncertain``, and contributes a bounded evidence bonus only if
  the hindcast ablation (spec §7.3) earns it. There is no calibrated
  P(breach | expansion%) model and none is manufactured here.
- **Fail-closed degradation (§3.2).** A missing input yields
  ``breach_likelihood=None`` + ``missing_inputs`` — never a fabricated
  number, never an imputed prior.
- **Pure function.** No I/O, no model loading, no environment reads
  (Hard Rule 6): inputs are passed in, same inputs -> identical output.
  Runtime demotion (``SIREN_ML_DEMOTE``) is applied by the caller via
  :func:`apply_demotion` before calling :func:`compose`.

The odds-update math is extracted verbatim from
``DynamicEscalationScorer.combine_with_static`` (which now delegates
here) so the batch runner and the runtime share one implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Scope = Literal[
    "in_scope",
    "out_of_scope_window",
    "out_of_scope_orbit",
    "out_of_scope_lake",
    "no_sar_coverage",
]

#: Clipping epsilon — isotonic/Platt calibration saturates to 0/1; clip
#: into the open interval so odds ratios stay finite (house convention).
EPS = 1e-4

#: Expansion percentage that maps to the full evidence bonus — the
#: deterministic critical-tier reference (PRD §9.5).
CRITICAL_EXPANSION_PCT = 40.0

#: Evidence-bonus weight. v1 = 0.0 (frozen for the hindcast, spec §3.2);
#: the §7.3 ablation may promote CANDIDATE_EVIDENCE_WEIGHT (0.10) only if
#: recall @ 10% FAR improves with Brier degradation <= +0.01.
DEFAULT_EVIDENCE_WEIGHT = 0.0
CANDIDATE_EVIDENCE_WEIGHT = 0.10

METHOD = "breach_likelihood_v1"


@dataclass(frozen=True)
class SarEvidence:
    """Tier C output. All fields optional — absence is honest, never imputed."""

    expansion_pct: float | None = None  # neural Δp, lake-vicinity / baseline
    ci90_low: float | None = None       # σ-conformal interval (floor-verified)
    ci90_high: float | None = None
    trend_uncertain: bool = False       # CI90 includes zero
    scope: Scope = "no_sar_coverage"    # from siren.scope.scope_for_date
    source: Literal["neural_primary", "deterministic_fallback"] = (
        "deterministic_fallback"
    )


@dataclass
class BreachLikelihood:
    """Composed breach-likelihood product (spec §3.1)."""

    lake_id: str
    p_static: float | None      # Tier A (None = lake not in model domain)
    p_dynamic: float | None     # Tier B (None = no weather coverage)
    p_posterior: float | None   # odds-update(A, B); None if either missing
    evidence_bonus: float       # 0.0 unless the §7.3 ablation promotes it
    breach_likelihood: float | None  # final score; None if p_posterior None
    degraded: bool              # True if any input missing/degraded
    missing_inputs: list[str]   # e.g. ["p_dynamic: no POWER coverage"]
    scope: Scope
    reasons: list[str]          # >=3 entries when breach_likelihood >= 0.5
    method: str = METHOD

    def to_dict(self) -> dict[str, Any]:
        return {
            "lake_id": self.lake_id,
            "p_static": self.p_static,
            "p_dynamic": self.p_dynamic,
            "p_posterior": self.p_posterior,
            "evidence_bonus": self.evidence_bonus,
            "breach_likelihood": self.breach_likelihood,
            "degraded": self.degraded,
            "missing_inputs": list(self.missing_inputs),
            "scope": self.scope,
            "reasons": list(self.reasons),
            "method": self.method,
        }


def odds_update(
    p_static: float,
    p_dynamic: float,
    base_rate: float,
    eps: float = EPS,
) -> dict[str, float]:
    """Odds-update the static prior by the dynamic likelihood ratio.

    Extracted verbatim from ``DynamicEscalationScorer.combine_with_static``
    (which delegates here — no behaviour change):

        lr          = (p_dynamic / (1 - p_dynamic)) / (base_rate / (1 - base_rate))
        post_odds   = (p_static / (1 - p_static)) * lr
        p_posterior = post_odds / (1 + post_odds)

    All three probabilities are clipped into ``(eps, 1 - eps)`` first —
    isotonic/Platt calibration saturates to 0/1 and raw odds would blow up.
    """
    p_dyn = float(np.clip(p_dynamic, eps, 1 - eps))
    p_sta = float(np.clip(p_static, eps, 1 - eps))
    base = float(np.clip(base_rate, eps, 1 - eps))

    lr = (p_dyn / (1 - p_dyn)) / (base / (1 - base))
    post_odds = (p_sta / (1 - p_sta)) * lr
    return {
        "p_posterior": round(post_odds / (1 + post_odds), 4),
        "likelihood_ratio": round(lr, 3),
        "base_rate": base,
    }


def evidence_bonus_term(sar: SarEvidence, w_e: float) -> float:
    """Bounded Tier C evidence bonus (spec §3.2).

        w_e * 1[CI90 excludes zero on the positive side, in scope]
            * min(expansion_pct / 40, 1)

    Fires only when the σ-conformal CI90 lies entirely above zero AND the
    expansion is positive AND the observation is inside the certified
    scope — out-of-scope SAR never moves the score (spec §3.2: the
    multi-lake path is scored from A x B alone). ``w_e = 0.0`` in v1;
    promotion is decided by the hindcast ablation (spec §7.3), never here.
    """
    if w_e <= 0.0:
        return 0.0
    if sar.scope != "in_scope":
        return 0.0
    if (sar.expansion_pct is None or sar.ci90_low is None
            or sar.ci90_high is None):
        return 0.0
    if not (sar.ci90_high > 0.0 and sar.ci90_low > 0.0):
        return 0.0
    if sar.expansion_pct <= 0.0:
        return 0.0
    return float(w_e) * min(sar.expansion_pct / CRITICAL_EXPANSION_PCT, 1.0)


def apply_demotion(
    p_static: float | None,
    p_dynamic: float | None,
    demoted: set[str],
) -> tuple[float | None, float | None, list[str]]:
    """Drop inputs whose components are runtime-demoted (SIREN_ML_DEMOTE).

    Pure mapping — the caller reads the demotion set via
    ``siren.ml.promotion.demoted_components()`` so this module stays free
    of environment reads. A demoted component behaves exactly as if its
    input were unavailable: the score degrades visibly rather than
    silently falling back to a weaker mix (spec §3.2). Returns the
    dropped inputs plus the names of the inputs that were dropped, so
    the caller can pass an honest missing-cause to :func:`compose`
    (a demoted component is not the same event as absent weather
    coverage — the provenance must say which).
    """
    dropped: list[str] = []
    if "all" in demoted or "susceptibility" in demoted:
        p_static = None
        dropped.append("p_static")
    if "all" in demoted or "dynamic_escalation" in demoted:
        p_dynamic = None
        dropped.append("p_dynamic")
    return p_static, p_dynamic, dropped


def _sar_reason(sar: SarEvidence) -> str:
    """Tier C line for the reasons array (spec §3.3 item 4)."""
    if sar.expansion_pct is not None:
        ci = ""
        if sar.ci90_low is not None and sar.ci90_high is not None:
            ci = f" CI90 [{sar.ci90_low:.1f}, {sar.ci90_high:.1f}]"
        trend = " (trend uncertain — CI90 includes zero)" if sar.trend_uncertain else ""
        return f"SAR expansion {sar.expansion_pct:+.1f}%{ci}{trend}"
    if sar.scope != "in_scope":
        return f"SAR out of certified scope ({sar.scope}) — scored from A×B alone"
    return "no SAR expansion evidence for this observation"


def compose(
    p_static: float | None,
    p_dynamic: float | None,
    sar: SarEvidence,
    base_rate: float,
    *,
    lake_id: str = "",
    susceptibility_reasons: list[str] | None = None,
    escalation_reasons: list[str] | None = None,
    evidence_weight: float | None = None,
    p_static_missing_cause: str = "susceptibility prior unavailable",
    p_dynamic_missing_cause: str = "no POWER weather coverage",
) -> BreachLikelihood:
    """Compose Tier A + Tier B (+ Tier C evidence) into a BreachLikelihood.

    Pure: no I/O, no model loading, no environment reads. Missing inputs
    degrade fail-closed (``breach_likelihood=None`` + ``missing_inputs``)
    — never fabricated, never imputed (spec §3.2). Non-finite floats
    (NaN from upstream batch scoring) count as missing — a NaN score is
    not a number and must not reach the composed output.

    ``susceptibility_reasons`` / ``escalation_reasons`` are the component
    scorers' reason arrays (SHAP top contributions); when provided their
    leading entries open the reasons array per spec §3.3's fixed order.
    The ``*_missing_cause`` strings let a demoting caller record WHY an
    input is absent (demotion ≠ absent coverage — provenance honesty).
    """
    w_e = DEFAULT_EVIDENCE_WEIGHT if evidence_weight is None else float(evidence_weight)

    if base_rate is None or not np.isfinite(base_rate):
        raise ValueError(f"base_rate must be finite, got {base_rate!r}")

    missing: list[str] = []
    if p_static is None or not np.isfinite(p_static):
        missing.append(f"p_static: {p_static_missing_cause}")
    if p_dynamic is None or not np.isfinite(p_dynamic):
        missing.append(f"p_dynamic: {p_dynamic_missing_cause}")

    p_posterior: float | None = None
    likelihood_ratio: float | None = None
    clipped_base = float(np.clip(base_rate, EPS, 1 - EPS))
    if not missing:
        upd = odds_update(p_static, p_dynamic, base_rate)
        p_posterior = upd["p_posterior"]
        likelihood_ratio = upd["likelihood_ratio"]

    bonus = 0.0
    breach_likelihood: float | None = None
    if p_posterior is not None:
        bonus = round(evidence_bonus_term(sar, w_e), 4)
        breach_likelihood = round(
            float(np.clip(p_posterior + bonus, 0.0, 1.0)), 4
        )

    # --- Reasons (spec §3.3, fixed order) ---------------------------------
    reasons: list[str] = []
    if p_static is not None:
        if susceptibility_reasons:
            reasons.append(susceptibility_reasons[0])
        else:
            reasons.append(f"susceptibility p_static={p_static:.3f}")
    if p_dynamic is not None:
        if escalation_reasons:
            reasons.append(escalation_reasons[0])
        else:
            reasons.append(f"escalation p_dynamic={p_dynamic:.3f}")
    if p_posterior is not None:
        reasons.append(
            f"likelihood_ratio={likelihood_ratio:.2f} vs base_rate="
            f"{clipped_base:.3f} → p_posterior={p_posterior:.3f}"
        )
        if bonus > 0.0:
            reasons.append(f"SAR evidence bonus +{bonus:.3f} (CI90 excludes zero)")
    reasons.append(_sar_reason(sar))
    reasons.extend(missing)

    # Hard Rule 5: >=3 entries whenever the score is elevated+.
    if breach_likelihood is not None and breach_likelihood >= 0.5:
        while len(reasons) < 3:
            reasons.append("composed breach likelihood >= 0.5")

    return BreachLikelihood(
        lake_id=lake_id,
        p_static=p_static,
        p_dynamic=p_dynamic,
        p_posterior=p_posterior,
        evidence_bonus=bonus,
        breach_likelihood=breach_likelihood,
        degraded=bool(missing),
        missing_inputs=missing,
        scope=sar.scope,
        reasons=reasons,
        method=METHOD,
    )
