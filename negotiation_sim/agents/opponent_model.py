from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from negotiation_sim.agents.base import AgentBase
from negotiation_sim.core.scenario import ScenarioSpec


def _softmax(x: np.ndarray, tau: float = 1.0) -> np.ndarray:
    tau = max(1e-6, float(tau))
    z = x / tau
    z = z - z.max()
    e = np.exp(z)
    s = e.sum()
    return e / (s if s > 0 else 1.0)


@dataclass
class BayesianOpponentModelAgent(AgentBase):
    """
    Simplified opponent modeling:
    - maintains a belief over opponent reservation utility (grid)
    - uses observed accept/reject signals implicitly via offer history

    This is not a full GENIUS-style model, but it generates interpretable behavior:
    it adapts concession speed when it infers the opponent is tough.
    """

    reservation_grid: np.ndarray = field(default_factory=lambda: np.linspace(0.2, 0.8, 13))
    belief: np.ndarray | None = None
    tau: float = 0.15
    base_concession: float = 0.4  # how much we concede by end if opponent seems easy

    def _init_if_needed(self) -> None:
        if self.belief is None:
            self.belief = np.ones(len(self.reservation_grid), dtype=float)
            self.belief = self.belief / self.belief.sum()

    def _update_belief(self, scenario: ScenarioSpec, state: Mapping[str, Any]) -> None:
        self._init_if_needed()
        history = list(state["offer_history"])
        if not history:
            return

        # Heuristic update: if offers have been far from our own "good" range,
        # assume opponent has higher reservation (tougher), and shift belief upward.
        last_offer = history[-1]
        my_u = float(scenario.utilities[self.agent_id].utility(last_offer))
        signal = 1.0 - my_u  # low my utility => likely opponent is pushing

        # Likelihood: higher reservations more likely when signal is high.
        grid = self.reservation_grid
        likelihood = 0.2 + 0.8 * (signal * grid + (1 - signal) * (1 - grid))
        self.belief = self.belief * likelihood
        self.belief = self.belief / (self.belief.sum() if self.belief.sum() > 0 else 1.0)

    def _estimated_opponent_toughness(self) -> float:
        self._init_if_needed()
        assert self.belief is not None
        return float((self.belief * self.reservation_grid).sum())

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        self._update_belief(scenario, state)

        tf = float(state["time_fraction"])
        opp_res_est = self._estimated_opponent_toughness()

        # If opponent seems tough, we concede less (lower base_concession).
        concession_end = float(self.base_concession * (1.0 - 0.6 * (opp_res_est - 0.2) / 0.6))
        concession_end = float(np.clip(concession_end, 0.15, 0.6))

        # Target utility decreases over time (concession), modulated by opponent toughness.
        my_res = float(scenario.utilities[self.agent_id].reservation_utility)
        start = 0.95
        end = max(my_res, 0.95 - concession_end)
        target = float(start + (end - start) * tf)

        # Choose offer maximizing a weighted score:
        # - high self utility
        # - moderate preference for being "likely acceptable" given toughness estimate (proxy: avoid extreme self-favoring)
        scores = []
        offers = state["outcomes"]
        for o in offers:
            u = float(scenario.utilities[self.agent_id].utility(o))
            # proxy acceptability: closer to target means more concessionary / balanced
            acc = -abs(u - target)
            scores.append(2.0 * u + 0.6 * acc)
        probs = _softmax(np.asarray(scores, dtype=float), tau=self.tau)
        rng: np.random.Generator = state["rng"]
        idx = int(rng.choice(len(offers), p=probs))
        return dict(offers[idx])

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        self._update_belief(scenario, state)

        tf = float(state["time_fraction"])
        my_res = float(scenario.utilities[self.agent_id].reservation_utility)
        opp_tough = self._estimated_opponent_toughness()

        # Accept a bit earlier if opponent seems tough (avoid deadlock).
        start = 0.9
        end = max(my_res, 0.35 + 0.15 * (opp_tough - 0.2) / 0.6)
        threshold = float(start + (end - start) * tf)

        my_u = float(scenario.utilities[self.agent_id].utility(offer))
        return my_u >= threshold

