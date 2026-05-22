from __future__ import annotations

from negotiation_sim.agents.heuristics import ConcederAgent, HardlinerAgent
from negotiation_sim.core.scenario import generate_scenario
from negotiation_sim.core.simulator import run_episode
from negotiation_sim.core.types import DeadlineType, InfoCondition, ProtocolType


def test_alternating_offers_deterministic_trace() -> None:
    scenario = generate_scenario(
        scenario_id="DET",
        protocol=ProtocolType.ALTERNATING_OFFERS,
        info_condition=InfoCondition.INCOMPLETE,
        deadline_type=DeadlineType.HARD,
        n_agents=2,
        n_issues=3,
        seed=123,
        max_rounds=20,
    )
    agents = {
        "A1": HardlinerAgent(agent_id="A1"),
        "A2": ConcederAgent(agent_id="A2"),
    }

    r1, t1 = run_episode(scenario=scenario, agents=agents, episode_id="E1", seed=999)
    r2, t2 = run_episode(scenario=scenario, agents=agents, episode_id="E1", seed=999)

    assert r1 == r2
    assert len(t1) == len(t2)
    # Check first few offers match exactly
    for i in range(min(5, len(t1))):
        assert t1[i].offer == t2[i].offer

