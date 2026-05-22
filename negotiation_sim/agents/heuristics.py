from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from negotiation_sim.agents.base import AgentBase
from negotiation_sim.core.scenario import ScenarioSpec


def _self_utility(scenario: ScenarioSpec, agent_id: str, offer: Mapping[str, Any]) -> float:
    return float(scenario.utilities[agent_id].utility(offer))


def _time_fraction(state: Mapping[str, Any]) -> float:
    return float(state["time_fraction"])


def _best_offer_for_self(state: Mapping[str, Any], *, agent_id: str) -> dict[str, Any]:
    scenario: ScenarioSpec = state["scenario"]
    outcomes = state["outcomes"]
    best = None
    best_u = -1.0
    for o in outcomes:
        u = _self_utility(scenario, agent_id, o)
        if u > best_u:
            best_u = u
            best = o
    return dict(best or {})


def _random_offer(state: Mapping[str, Any]) -> dict[str, Any]:
    rng: np.random.Generator = state["rng"]
    outcomes = state["outcomes"]
    return dict(outcomes[int(rng.integers(0, len(outcomes)))])


@dataclass
class RandomAgent(AgentBase):
    accept_threshold: float = 0.5

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        return _random_offer(state)

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        u = _self_utility(scenario, self.agent_id, offer)
        return u >= max(self.accept_threshold, scenario.utilities[self.agent_id].reservation_utility)


@dataclass
class HardlinerAgent(AgentBase):
    """Barely concedes; accepts only very good offers until very late."""

    start_threshold: float = 0.9
    end_threshold: float = 0.75

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        return _best_offer_for_self(state, agent_id=self.agent_id)

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        tf = _time_fraction(state)
        threshold = float(self.start_threshold + (self.end_threshold - self.start_threshold) * tf)
        threshold = max(threshold, scenario.utilities[self.agent_id].reservation_utility)
        return _self_utility(scenario, self.agent_id, offer) >= threshold


@dataclass
class ConcederAgent(AgentBase):
    """Concedes quickly over time; good for reaching agreement early."""

    start_threshold: float = 0.9
    end_threshold: float = 0.3

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        tf = _time_fraction(state)
        target = float(self.start_threshold + (self.end_threshold - self.start_threshold) * tf)
        target = max(target, scenario.utilities[self.agent_id].reservation_utility)

        # Pick offer closest to target utility (for self), to model concessions.
        best_offer = None
        best_dist = 1e9
        for o in state["outcomes"]:
            u = _self_utility(scenario, self.agent_id, o)
            dist = abs(u - target)
            if dist < best_dist:
                best_dist = dist
                best_offer = o
        return dict(best_offer or _random_offer(state))

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        tf = _time_fraction(state)
        threshold = float(self.start_threshold + (self.end_threshold - self.start_threshold) * tf)
        threshold = max(threshold, scenario.utilities[self.agent_id].reservation_utility)
        return _self_utility(scenario, self.agent_id, offer) >= threshold


@dataclass
class BoulwareAgent(AgentBase):
    """Holds firm early, then concedes sharply near the deadline."""

    start_threshold: float = 0.95
    end_threshold: float = 0.35
    steepness: float = 6.0

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        tf = _time_fraction(state)
        # Sigmoid-style concession: slow then fast
        x = (tf - 0.7) * float(self.steepness)
        sigma = 1.0 / (1.0 + float(np.exp(-x)))
        target = float(self.start_threshold + (self.end_threshold - self.start_threshold) * sigma)
        target = max(target, scenario.utilities[self.agent_id].reservation_utility)

        best_offer = None
        best_dist = 1e9
        for o in state["outcomes"]:
            u = _self_utility(scenario, self.agent_id, o)
            dist = abs(u - target)
            if dist < best_dist:
                best_dist = dist
                best_offer = o
        return dict(best_offer or _best_offer_for_self(state, agent_id=self.agent_id))

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        tf = _time_fraction(state)
        x = (tf - 0.7) * float(self.steepness)
        sigma = 1.0 / (1.0 + float(np.exp(-x)))
        threshold = float(self.start_threshold + (self.end_threshold - self.start_threshold) * sigma)
        threshold = max(threshold, scenario.utilities[self.agent_id].reservation_utility)
        return _self_utility(scenario, self.agent_id, offer) >= threshold


@dataclass
class TitForTatAgent(AgentBase):
    """
    Mirrors opponent concession rate: if opponent concedes, concede similarly.
    This is simplified but produces interpretable trajectories for plotting.
    """

    base_threshold: float = 0.85
    min_threshold: float = 0.35

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        history = list(state["offer_history"])
        if len(history) < 2:
            return _best_offer_for_self(state, agent_id=self.agent_id)

        my_last = history[-2]
        opp_last = history[-1]
        my_u_prev = _self_utility(scenario, self.agent_id, my_last)
        my_u_now = _self_utility(scenario, self.agent_id, opp_last)
        delta = my_u_now - my_u_prev  # if opponent improved my utility, they conceded

        target = float(self.base_threshold - max(0.0, delta))
        target = max(float(self.min_threshold), max(target, scenario.utilities[self.agent_id].reservation_utility))

        best_offer = None
        best_dist = 1e9
        for o in state["outcomes"]:
            u = _self_utility(scenario, self.agent_id, o)
            dist = abs(u - target)
            if dist < best_dist:
                best_dist = dist
                best_offer = o
        return dict(best_offer or _random_offer(state))

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        threshold = max(float(self.min_threshold), scenario.utilities[self.agent_id].reservation_utility)
        return _self_utility(scenario, self.agent_id, offer) >= threshold

