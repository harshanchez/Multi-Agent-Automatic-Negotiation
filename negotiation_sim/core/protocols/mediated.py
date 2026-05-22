from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from negotiation_sim.core.scenario import ScenarioSpec, enumerate_outcomes
from negotiation_sim.core.types import EpisodeResult, TraceEvent
from negotiation_sim.eval.metrics import gini_coefficient


@dataclass(frozen=True)
class MediatedConfig:
    max_rounds: int
    sample_outcomes: int = 3000
    fairness_weight: float = 0.5  # trades off welfare vs fairness (lower gini)


def _mediator_pick_offer(
    scenario: ScenarioSpec,
    *,
    outcomes: list[dict[str, Any]],
    rng: np.random.Generator,
    sample_outcomes: int,
    fairness_weight: float,
) -> dict[str, Any]:
    if not outcomes:
        return {}
    k = min(int(sample_outcomes), len(outcomes))
    idxs = rng.choice(len(outcomes), size=k, replace=False)
    best = outcomes[int(idxs[0])]
    best_score = -1e9

    for idx in idxs:
        o = outcomes[int(idx)]
        utils = [float(scenario.utilities[aid].utility(o)) for aid in scenario.agent_ids]
        welfare = float(sum(utils))
        gini = float(gini_coefficient(utils))
        score = welfare - float(fairness_weight) * gini
        if score > best_score:
            best_score = score
            best = o
    return dict(best)


def run_mediated_protocol(
    *,
    scenario: ScenarioSpec,
    agents: Mapping[str, Any],
    episode_id: str,
    seed: int,
    config: MediatedConfig | None = None,
) -> tuple[EpisodeResult, list[TraceEvent]]:
    """
    Mediated negotiation protocol (simplified):
    - Mediator proposes offers (optimized for welfare/fairness on sampled outcomes).
    - Agents accept/reject; if all accept => agreement.
    """

    rng = np.random.default_rng(seed)
    max_rounds = int((config.max_rounds if config else scenario.max_rounds))
    cfg = config or MediatedConfig(max_rounds=max_rounds)

    outcomes = list(enumerate_outcomes(scenario.issues))
    offer_history: list[dict[str, Any]] = []
    trace: list[TraceEvent] = []
    current_offer: dict[str, Any] | None = None

    for round_idx in range(max_rounds):
        time_fraction = (round_idx + 1) / max_rounds
        state = {
            "scenario": scenario,
            "round_idx": round_idx,
            "max_rounds": max_rounds,
            "time_fraction": float(time_fraction),
            "offer_history": offer_history,
            "current_offer": current_offer,
            "rng": rng,
            "outcomes": outcomes,
        }

        candidate = _mediator_pick_offer(
            scenario,
            outcomes=outcomes,
            rng=rng,
            sample_outcomes=int(cfg.sample_outcomes),
            fairness_weight=float(cfg.fairness_weight),
        )
        current_offer = dict(candidate)
        offer_history.append(current_offer)

        accepted_all = True
        for aid in scenario.agent_ids:
            if not bool(agents[aid].respond(state, current_offer)):
                accepted_all = False
                break

        utilities = {aid: float(scenario.utilities[aid].utility(current_offer)) for aid in scenario.agent_ids}
        trace.append(
            TraceEvent(
                episode_id=episode_id,
                scenario_id=scenario.scenario_id,
                protocol=scenario.protocol.value,
                round_idx=round_idx,
                proposer_id="MEDIATOR",
                offer=current_offer,
                accepted_by="ALL" if accepted_all else None,
                terminated=bool(accepted_all),
                info_condition=scenario.info_condition.value,
                deadline_type=scenario.deadline_type.value,
                time_fraction=float(time_fraction),
                utilities=utilities,
            )
        )

        if accepted_all:
            break

    agreement = bool(trace and trace[-1].terminated)
    final_offer = current_offer if agreement else None
    final_utilities = (
        {aid: float(scenario.utilities[aid].utility(final_offer or {})) for aid in scenario.agent_ids}
        if agreement
        else {aid: 0.0 for aid in scenario.agent_ids}
    )
    result = EpisodeResult(
        episode_id=episode_id,
        scenario_id=scenario.scenario_id,
        protocol=scenario.protocol.value,
        agreement=agreement,
        rounds=len(trace),
        agreement_offer=final_offer,
        utilities=final_utilities,
        info_condition=scenario.info_condition.value,
        deadline_type=scenario.deadline_type.value,
        seed=int(seed),
    )
    return result, trace

