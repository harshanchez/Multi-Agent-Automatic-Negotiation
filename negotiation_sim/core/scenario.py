from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np

from negotiation_sim.core.types import DeadlineType, InfoCondition, Issue, ProtocolType
from negotiation_sim.core.utility import (
    UtilitySpec,
    interdependent_utility,
    linear_additive_utility,
    nonlinear_diminishing_returns,
)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    protocol: ProtocolType
    info_condition: InfoCondition
    deadline_type: DeadlineType
    max_rounds: int
    issues: list[Issue]
    agent_ids: list[str]
    utilities: dict[str, UtilitySpec]
    seed: int


def enumerate_outcomes(issues: list[Issue]) -> Iterable[dict[str, Any]]:
    names = [i.name for i in issues]
    grids = [list(i.values) for i in issues]
    for combo in itertools.product(*grids):
        yield dict(zip(names, combo, strict=True))


def _random_scores_for_issue(values: list[Any], rng: np.random.Generator) -> dict[Any, float]:
    raw = rng.random(len(values))
    # normalize into [0, 1]
    raw = raw / (raw.max() if raw.max() > 0 else 1.0)
    return {v: float(s) for v, s in zip(values, raw, strict=True)}


def generate_scenario(
    *,
    scenario_id: str,
    protocol: ProtocolType,
    info_condition: InfoCondition,
    deadline_type: DeadlineType,
    n_agents: int,
    n_issues: int,
    seed: int,
    max_rounds: int | None = None,
) -> ScenarioSpec:
    rng = np.random.default_rng(seed)
    agent_ids = [f"A{i+1}" for i in range(n_agents)]
    max_rounds = int(max_rounds or (30 if deadline_type != DeadlineType.NONE else 50))

    # Standard discrete issues. Keeping these human-readable helps paper reporting.
    base_issues = [
        Issue("price", list(range(50, 151, 10))),  # 50..150
        Issue("delivery_days", [1, 2, 3, 5, 7, 10, 14]),
        Issue("warranty_months", [0, 3, 6, 12, 18, 24]),
        Issue("quality_level", [1, 2, 3, 4, 5]),
        Issue("support_level", [0, 1, 2, 3]),  # 0=none,3=premium
        Issue("payment_terms", ["prepaid", "net7", "net15", "net30"]),
        Issue("return_window_days", [0, 7, 14, 30]),
        Issue("bundle_units", [1, 2, 3, 5, 10]),
        Issue("carbon_offset", [0, 1]),  # 0=no,1=yes
        Issue("customization", [0, 1, 2, 3]),
    ]
    issues = base_issues[: max(1, min(len(base_issues), n_issues))]

    utilities: dict[str, UtilitySpec] = {}
    for agent_id in agent_ids:
        issue_weights = {iss.name: float(rng.uniform(0.5, 2.0)) for iss in issues}
        value_scores = {iss.name: _random_scores_for_issue(list(iss.values), rng) for iss in issues}

        # Make some issues "naturally" monotonic for realism: buyers prefer lower price, faster delivery, etc.
        if "price" in value_scores:
            vs = list(issues[[i.name for i in issues].index("price")].values)
            # higher score for lower price
            value_scores["price"] = {v: float((max(vs) - v) / (max(vs) - min(vs))) for v in vs}
        if "delivery_days" in value_scores:
            vs = list(issues[[i.name for i in issues].index("delivery_days")].values)
            value_scores["delivery_days"] = {
                v: float((max(vs) - v) / (max(vs) - min(vs))) for v in vs
            }

        base = linear_additive_utility(issue_weights=issue_weights, value_scores=value_scores)

        # Utility family selection per agent to create diversity.
        family = rng.choice(["linear", "nonlinear", "interdependent"], p=[0.5, 0.3, 0.2])
        if family == "nonlinear":
            u_fn = nonlinear_diminishing_returns(base, curvature=float(rng.uniform(1.5, 3.5)))
        elif family == "interdependent":
            def interaction(o: Mapping[str, Any]) -> float:
                # Example interaction: higher quality is extra valuable when warranty is also high.
                q = float(o.get("quality_level", 0))
                w = float(o.get("warranty_months", 0))
                return (q / 5.0) * (w / 24.0)

            u_fn = interdependent_utility(base, interaction=interaction, interaction_weight=float(rng.uniform(0.1, 0.3)))
        else:
            u_fn = base

        reservation = float(rng.uniform(0.2, 0.5))
        utilities[agent_id] = UtilitySpec(reservation_utility=reservation, utility_fn=u_fn)

    return ScenarioSpec(
        scenario_id=scenario_id,
        protocol=protocol,
        info_condition=info_condition,
        deadline_type=deadline_type,
        max_rounds=max_rounds,
        issues=issues,
        agent_ids=agent_ids,
        utilities=utilities,
        seed=seed,
    )


def benchmark_suite(*, seed: int = 123, n: int = 50) -> list[ScenarioSpec]:
    """
    Reproducible suite spanning key dimensions from the synopsis.
    """

    rng = np.random.default_rng(seed)
    protocols = [ProtocolType.ALTERNATING_OFFERS, ProtocolType.AUCTION, ProtocolType.MEDIATED]
    info_conditions = [InfoCondition.COMPLETE, InfoCondition.INCOMPLETE, InfoCondition.UNCERTAIN]
    deadlines = [DeadlineType.NONE, DeadlineType.SOFT, DeadlineType.HARD]
    agents_options = [2, 3, 5, 10]
    issues_options = [1, 3, 5]

    specs: list[ScenarioSpec] = []
    combos = list(itertools.product(protocols, info_conditions, deadlines, agents_options, issues_options))
    rng.shuffle(combos)
    for idx in range(min(n, len(combos))):
        protocol, info_c, dl, n_agents, n_issues = combos[idx]
        s_seed = int(rng.integers(0, 2**31 - 1))
        scenario_id = f"S{idx+1:03d}_{protocol.value}_{info_c.value}_{dl.value}_A{n_agents}_I{n_issues}"
        specs.append(
            generate_scenario(
                scenario_id=scenario_id,
                protocol=protocol,
                info_condition=info_c,
                deadline_type=dl,
                n_agents=n_agents,
                n_issues=n_issues,
                seed=s_seed,
            )
        )
    return specs

