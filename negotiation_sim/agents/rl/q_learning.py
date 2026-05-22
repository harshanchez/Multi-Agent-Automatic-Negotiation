from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from negotiation_sim.agents.base import AgentBase
from negotiation_sim.core.scenario import ScenarioSpec


def _bucket(value: float, *, n: int) -> int:
    v = float(np.clip(value, 0.0, 1.0))
    return int(min(n - 1, max(0, int(v * n))))


def _self_u(scenario: ScenarioSpec, agent_id: str, offer: Mapping[str, Any]) -> float:
    return float(scenario.utilities[agent_id].utility(offer))


def _candidate_offers(state: Mapping[str, Any], *, agent_id: str, top_k: int = 30) -> list[dict[str, Any]]:
    scenario: ScenarioSpec = state["scenario"]
    offers = list(state["outcomes"])
    scored = sorted(((float(_self_u(scenario, agent_id, o)), o) for o in offers), key=lambda t: t[0], reverse=True)
    top = [dict(o) for _, o in scored[: max(5, min(top_k, len(scored)))]]
    # Add some random offers to promote exploration/diversity.
    rng: np.random.Generator = state["rng"]
    for _ in range(min(10, len(offers))):
        top.append(dict(offers[int(rng.integers(0, len(offers)))]))
    # Deduplicate by tuple of values (stable).
    seen = set()
    out = []
    for o in top:
        key = tuple(sorted(o.items()))
        if key not in seen:
            seen.add(key)
            out.append(o)
    return out


@dataclass
class QLearningNegotiationAgent(AgentBase):
    """
    Lightweight tabular Q-learning policy for choosing offers (actions).

    State features:
    - time bucket
    - last offer self-utility bucket (if any)
    - best utility seen so far bucket
    """

    time_buckets: int = 10
    utility_buckets: int = 10
    epsilon: float = 0.15
    alpha: float = 0.1
    gamma: float = 0.95
    time_cost: float = 0.01
    top_k_actions: int = 30

    q_table: dict[tuple[int, int, int], np.ndarray] = field(default_factory=dict)
    last_state: tuple[int, int, int] | None = None
    last_action: int | None = None
    best_seen: float = 0.0

    def reset_episode(self) -> None:
        self.last_state = None
        self.last_action = None
        self.best_seen = 0.0

    def _encode_state(self, scenario: ScenarioSpec, state: Mapping[str, Any]) -> tuple[int, int, int]:
        tf = float(state["time_fraction"])
        t_b = int(min(self.time_buckets - 1, max(0, int(tf * self.time_buckets))))
        current_offer = state.get("current_offer")
        if current_offer:
            u = _self_u(scenario, self.agent_id, current_offer)
            self.best_seen = max(self.best_seen, u)
            last_b = _bucket(u, n=self.utility_buckets)
        else:
            last_b = 0
        best_b = _bucket(self.best_seen, n=self.utility_buckets)
        return (t_b, last_b, best_b)

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        candidates = _candidate_offers(state, agent_id=self.agent_id, top_k=self.top_k_actions)
        s = self._encode_state(scenario, state)

        if s not in self.q_table or self.q_table[s].shape[0] != len(candidates):
            self.q_table[s] = np.zeros(len(candidates), dtype=float)

        rng: np.random.Generator = state["rng"]
        if float(rng.random()) < float(self.epsilon):
            a = int(rng.integers(0, len(candidates)))
        else:
            a = int(np.argmax(self.q_table[s]))

        self.last_state = s
        self.last_action = a
        return dict(candidates[a])

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        my_u = _self_u(scenario, self.agent_id, offer)
        self.best_seen = max(self.best_seen, my_u)

        tf = float(state["time_fraction"])
        # Simple acceptance: accept if above reservation, with a time-dependent slack.
        reservation = float(scenario.utilities[self.agent_id].reservation_utility)
        threshold = float(max(reservation, 0.85 - 0.5 * tf))
        return my_u >= threshold

    def observe_transition(
        self,
        *,
        next_state: Mapping[str, Any],
        reward: float,
        done: bool,
        action_space_size: int,
    ) -> None:
        """
        Call from a training loop to update Q-table.
        """

        if self.last_state is None or self.last_action is None:
            return

        scenario: ScenarioSpec = next_state["scenario"]
        s = self.last_state
        a = int(self.last_action)
        ns = self._encode_state(scenario, next_state)

        if ns not in self.q_table or self.q_table[ns].shape[0] != action_space_size:
            self.q_table[ns] = np.zeros(action_space_size, dtype=float)

        q_sa = float(self.q_table[s][a])
        target = float(reward)
        if not done:
            target += float(self.gamma) * float(np.max(self.q_table[ns]))
        self.q_table[s][a] = q_sa + float(self.alpha) * (target - q_sa)

