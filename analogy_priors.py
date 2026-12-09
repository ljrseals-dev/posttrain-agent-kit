"""Analogy-prior layer for the post-training scheduler.

This is NOT physics. It encodes geometric intuitions from three sources
under a strict provenance policy:

  VALIDATED_ENGINEERING   Kutta-Joukowski (lift ~ rho*v*Gamma)
                          May inform *heuristic* utility shaping only.
  SPECULATIVE_PHYSICS     White toroidal warp-bubble optimization
                          May inform *scheduling cadence* heuristics only.
  UNVALIDATED_GENERATED   "UF-CLW 108-Geometry Flux-Sourced" (Grok output)
                          Inert. Logged for audit. Never enters any computation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional

class ScientificStatus(str, Enum):
    VALIDATED_ENGINEERING = "validated_engineering"   # real theorem, wrong domain for prediction
    SPECULATIVE_PHYSICS = "speculative_physics"       # unpublished optimization, no peer review
    UNVALIDATED_GENERATED = "unvalidated_generated"   # LLM-generated, no scientific standing

@dataclass(frozen=True)
class AnalogyPrior:
    name: str
    status: ScientificStatus
    source: str
    claim: str
    # A prior may shape the *heuristic* utility or cadence, but the weight is
    # bounded so a speculative term can never dominate a measured objective.
    max_weight: float = 0.0
    ablation_flag: str = "analogy_off"

# --- Kutta-Joukowski: heuristic shaping only --------------------------------
KUTTA_JOUKOWSKI = AnalogyPrior(
    name="lift_circulation_prior",
    status=ScientificStatus.VALIDATED_ENGINEERING,
    source="Kutta (1902); Joukowski (1906)",
    claim="Lift per unit span = rho * v * Gamma (2D, inviscid, irrotational).",
    max_weight=0.15,           # small shaping term; cannot exceed 15% of utility
    ablation_flag="no_lift_prior",
)

# --- White toroidal warp optimization: cadence heuristic only ---------------
WHITE_TOROIDAL = AnalogyPrior(
    name="oscillating_cadence_prior",
    status=ScientificStatus.SPECULATIVE_PHYSICS,
    source="White (Eagleworks, unpublished optimization)",
    claim=("Toroidal bubble with oscillating wall claimed to reduce required "
           "exotic energy. No peer-reviewed validation; not a NASA theorem."),
    max_weight=0.0,            # zero weight on utility; cadence only
    ablation_flag="fixed_cadence",
)

# --- UF-CLW 108: inert, audit-only ------------------------------------------
UF_CLW_108 = AnalogyPrior(
    name="uf_clw_108_flux_closure",
    status=ScientificStatus.UNVALIDATED_GENERATED,
    source="Grok 4 output, Dec 2025 (archive.org), 'UF-CLW 108-Geometry Flux-Sourced'",
    claim=("Claims a quantum flux density of 9.337e27 W/m^3 removes the exotic-"
           "matter requirement for warp. Generated construct; no validation."),
    max_weight=0.0,            # MUST remain zero
    ablation_flag="n/a",
)

ANALOGY_REGISTRY = [KUTTA_JOUKOWSKI, WHITE_TOROIDAL, UF_CLW_108]

def assert_priors_are_heuristic_only(registry=ANALOGY_REGISTRY) -> None:
    """Fail closed: an unvalidated prior may never carry utility weight."""
    for p in registry:
        if p.status is ScientificStatus.UNVALIDATED_GENERATED and p.max_weight != 0.0:
            raise AssertionError(
                f"{p.name}: UNVALIDATED_GENERATED prior assigned max_weight="
                f"{p.max_weight}; must be 0.0"
            )


def lift_prior_multiplier(est_quality_gain: float, lift_prior_weight: float,
                          data_density: float = 1.0, calibrated_mfu: float = 1.0) -> float:
    """Bounded tie-breaker: 1 + w*tanh(density*mfu*gain), w <= KUTTA_JOUKOWSKI.max_weight."""
    w = min(max(lift_prior_weight, 0.0), KUTTA_JOUKOWSKI.max_weight)
    return 1.0 + w * math.tanh(data_density * calibrated_mfu * est_quality_gain)


def oscillating_checkpoint_cadence(base_interval: int, loss_curvature: float,
                                   prior: AnalogyPrior = WHITE_TOROIDAL) -> int:
    """Cadence heuristic only: high curvature -> shorter interval (floor at base/4)."""
    if prior.status is not ScientificStatus.SPECULATIVE_PHYSICS:
        return base_interval
    factor = 1.0 - 0.75 * max(0.0, min(1.0, loss_curvature))
    return max(base_interval // 4, int(base_interval * factor))


def provenance_block(lift_prior_weight: float = 0.0) -> dict:
    return {
        "policy": "heuristic_only; no unvalidated prior may carry utility weight",
        "applied": [
            {"name": KUTTA_JOUKOWSKI.name, "status": KUTTA_JOUKOWSKI.status.value,
             "weight": min(lift_prior_weight, KUTTA_JOUKOWSKI.max_weight)},
            {"name": WHITE_TOROIDAL.name, "status": WHITE_TOROIDAL.status.value,
             "role": "checkpoint_cadence_heuristic"},
        ],
        "inert": [{"name": UF_CLW_108.name, "status": UF_CLW_108.status.value,
                   "note": "contributes to no metric, constraint, or gate"}],
    }


assert_priors_are_heuristic_only()
