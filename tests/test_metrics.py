from __future__ import annotations

from negotiation_sim.core.scenario import generate_scenario
from negotiation_sim.core.types import DeadlineType, InfoCondition, ProtocolType
from negotiation_sim.eval.metrics import gini_coefficient, nash_solution, pareto_efficiency_score, social_welfare


def test_gini_bounds() -> None:
    assert 0.0 <= gini_coefficient([1.0, 1.0, 1.0]) <= 1.0
    assert 0.0 <= gini_coefficient([0.0, 0.0, 0.0]) <= 1.0
    assert 0.0 <= gini_coefficient([1.0, 0.0, 0.0]) <= 1.0


def test_social_welfare() -> None:
    assert social_welfare({"A1": 0.2, "A2": 0.3}) == 0.5


def test_nash_solution_is_feasible() -> None:
    s = generate_scenario(
        scenario_id="T1",
        protocol=ProtocolType.ALTERNATING_OFFERS,
        info_condition=InfoCondition.COMPLETE,
        deadline_type=DeadlineType.NONE,
        n_agents=2,
        n_issues=3,
        seed=1,
    )
    nash = nash_solution(s)
    for aid, u in nash.utilities.items():
        assert 0.0 <= u <= 1.0


def test_pareto_score_in_range() -> None:
    s = generate_scenario(
        scenario_id="T2",
        protocol=ProtocolType.ALTERNATING_OFFERS,
        info_condition=InfoCondition.COMPLETE,
        deadline_type=DeadlineType.NONE,
        n_agents=2,
        n_issues=3,
        seed=2,
    )
    # best self offer for A1 should not break the score range
    offer = {iss.name: iss.values[0] for iss in s.issues}
    score = pareto_efficiency_score(s, {"A1": s.utilities["A1"].utility(offer), "A2": s.utilities["A2"].utility(offer)})
    assert 0.0 <= score <= 1.0

