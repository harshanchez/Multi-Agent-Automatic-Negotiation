from __future__ import annotations

from typing import Any, Mapping

from negotiation_sim.core.protocols.alternating_offers import run_alternating_offers
from negotiation_sim.core.protocols.auction import run_auction_protocol
from negotiation_sim.core.protocols.mediated import run_mediated_protocol
from negotiation_sim.core.scenario import ScenarioSpec
from negotiation_sim.core.types import EpisodeResult, ProtocolType, TraceEvent


def run_episode(
    *,
    scenario: ScenarioSpec,
    agents: Mapping[str, Any],
    episode_id: str,
    seed: int,
) -> tuple[EpisodeResult, list[TraceEvent]]:
    if scenario.protocol == ProtocolType.ALTERNATING_OFFERS:
        return run_alternating_offers(scenario=scenario, agents=agents, episode_id=episode_id, seed=seed)
    if scenario.protocol == ProtocolType.AUCTION:
        return run_auction_protocol(scenario=scenario, agents=agents, episode_id=episode_id, seed=seed)
    if scenario.protocol == ProtocolType.MEDIATED:
        return run_mediated_protocol(scenario=scenario, agents=agents, episode_id=episode_id, seed=seed)

    raise NotImplementedError(f"Protocol not implemented yet: {scenario.protocol.value}")

