from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from negotiation_sim.core.scenario import ScenarioSpec, enumerate_outcomes
from negotiation_sim.core.types import EpisodeResult, TraceEvent


@dataclass(frozen=True)
class AlternatingOffersConfig:
    max_rounds: int


def run_alternating_offers(
    *,
    scenario: ScenarioSpec,
    agents: Mapping[str, Any],
    episode_id: str,
    seed: int,
) -> tuple[EpisodeResult, list[TraceEvent]]:
    """
    Alternating offers protocol.

    Agents must implement:
    - `propose(state) -> offer_values: dict`
    - `respond(state, offer_values) -> bool` (accept?)
    - `agent_id` attribute
    """

    rng = np.random.default_rng(seed)
    max_rounds = int(scenario.max_rounds)

    outcome_cache = list(enumerate_outcomes(scenario.issues))
    offer_history: list[dict[str, Any]] = []
    trace: list[TraceEvent] = []

    current_offer: dict[str, Any] | None = None
    accepted_by: str | None = None

    for round_idx in range(max_rounds):
        proposer_id = scenario.agent_ids[round_idx % len(scenario.agent_ids)]
        proposer = agents[proposer_id]
        time_fraction = (round_idx + 1) / max_rounds

        state = {
            "scenario": scenario,
            "round_idx": round_idx,
            "max_rounds": max_rounds,
            "time_fraction": time_fraction,
            "offer_history": offer_history,
            "current_offer": current_offer,
            "rng": rng,
            "outcomes": outcome_cache,
        }

        proposed = proposer.propose(state)
        current_offer = dict(proposed)
        offer_history.append(current_offer)

        # Query other agents for acceptance in fixed order for determinism.
        accepted_by = None
        for responder_id in scenario.agent_ids:
            if responder_id == proposer_id:
                continue
            responder = agents[responder_id]
            if bool(responder.respond(state, current_offer)):
                accepted_by = responder_id
                break

        utilities = {aid: scenario.utilities[aid].utility(current_offer) for aid in scenario.agent_ids}
        terminated = accepted_by is not None
        trace.append(
            TraceEvent(
                episode_id=episode_id,
                scenario_id=scenario.scenario_id,
                protocol=scenario.protocol.value,
                round_idx=round_idx,
                proposer_id=proposer_id,
                offer=current_offer,
                accepted_by=accepted_by,
                terminated=terminated,
                info_condition=scenario.info_condition.value,
                deadline_type=scenario.deadline_type.value,
                time_fraction=float(time_fraction),
                utilities=utilities,
            )
        )

        if accepted_by is not None:
            break

    agreement = accepted_by is not None
    final_utilities = {aid: scenario.utilities[aid].utility(current_offer or {}) for aid in scenario.agent_ids}
    result = EpisodeResult(
        episode_id=episode_id,
        scenario_id=scenario.scenario_id,
        protocol=scenario.protocol.value,
        agreement=agreement,
        rounds=len(trace),
        agreement_offer=current_offer if agreement else None,
        utilities=final_utilities if agreement else {aid: 0.0 for aid in scenario.agent_ids},
        info_condition=scenario.info_condition.value,
        deadline_type=scenario.deadline_type.value,
        seed=int(seed),
    )
    return result, trace

