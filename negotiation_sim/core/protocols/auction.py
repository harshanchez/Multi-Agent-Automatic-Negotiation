from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from negotiation_sim.core.scenario import ScenarioSpec, enumerate_outcomes
from negotiation_sim.core.types import EpisodeResult, TraceEvent


@dataclass(frozen=True)
class AuctionConfig:
    max_rounds: int
    # If True, pick the bid with highest social welfare; otherwise pick random among top bids.
    welfare_selection: bool = True


def run_auction_protocol(
    *,
    scenario: ScenarioSpec,
    agents: Mapping[str, Any],
    episode_id: str,
    seed: int,
    config: AuctionConfig | None = None,
) -> tuple[EpisodeResult, list[TraceEvent]]:
    """
    Concurrent bidding protocol (simplified auction-like negotiation):
    - In each round, all agents submit an offer (bid).
    - The protocol selects one candidate offer (highest welfare by default).
    - Agents then decide to accept/reject that candidate.
    - If all accept, agreement; else next round.
    """

    rng = np.random.default_rng(seed)
    max_rounds = int((config.max_rounds if config else scenario.max_rounds))
    cfg = config or AuctionConfig(max_rounds=max_rounds)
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

        bids = []
        for aid in scenario.agent_ids:
            bid = dict(agents[aid].propose(state))
            bids.append((aid, bid))

        # Select candidate
        if scenario.agent_ids:
            if bool(cfg.welfare_selection):
                # score by social welfare (sum utilities)
                scored = []
                for proposer_id, bid in bids:
                    utils = {a: scenario.utilities[a].utility(bid) for a in scenario.agent_ids}
                    scored.append((float(sum(utils.values())), proposer_id, bid, utils))
                scored.sort(key=lambda t: t[0], reverse=True)
                _, proposer_id, candidate, utils = scored[0]
            else:
                proposer_id, candidate = bids[int(rng.integers(0, len(bids)))]
                utils = {a: scenario.utilities[a].utility(candidate) for a in scenario.agent_ids}
        else:
            proposer_id, candidate, utils = "NA", {}, {}

        current_offer = dict(candidate)
        offer_history.append(current_offer)

        accepted_all = True
        accepted_by = []
        for aid in scenario.agent_ids:
            if bool(agents[aid].respond(state, current_offer)):
                accepted_by.append(aid)
            else:
                accepted_all = False

        trace.append(
            TraceEvent(
                episode_id=episode_id,
                scenario_id=scenario.scenario_id,
                protocol=scenario.protocol.value,
                round_idx=round_idx,
                proposer_id=proposer_id,
                offer=current_offer,
                accepted_by="ALL" if accepted_all else None,
                terminated=bool(accepted_all),
                info_condition=scenario.info_condition.value,
                deadline_type=scenario.deadline_type.value,
                time_fraction=float(time_fraction),
                utilities={a: float(utils[a]) for a in scenario.agent_ids},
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

