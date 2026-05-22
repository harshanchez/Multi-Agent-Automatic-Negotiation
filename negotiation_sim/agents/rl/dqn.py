from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from negotiation_sim.agents.base import AgentBase
from negotiation_sim.agents.rl.q_learning import _candidate_offers, _self_u
from negotiation_sim.core.scenario import ScenarioSpec


def _state_features(scenario: ScenarioSpec, agent_id: str, state: Mapping[str, Any]) -> np.ndarray:
    tf = float(state["time_fraction"])
    cur = state.get("current_offer")
    cur_u = float(_self_u(scenario, agent_id, cur)) if cur else 0.0
    hist = list(state.get("offer_history", []))
    best = 0.0
    if hist:
        best = max(float(_self_u(scenario, agent_id, o)) for o in hist)
    reservation = float(scenario.utilities[agent_id].reservation_utility)
    return np.asarray([tf, cur_u, best, reservation], dtype=np.float32)


class _MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNNegotiationAgent(AgentBase):
    """
    Simple DQN-like policy for selecting offers from a dynamic candidate set.

    Practical note: since candidate offers vary by scenario, we use a fixed-size
    top-K candidate set and re-score each step. This keeps the demo trainable on a laptop.
    """

    top_k_actions: int = 40
    epsilon: float = 0.2
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.999
    lr: float = 1e-3
    gamma: float = 0.95
    device: str = "cpu"

    model: nn.Module | None = None
    optimizer: optim.Optimizer | None = None
    last_state: np.ndarray | None = None
    last_action: int | None = None

    def _ensure_model(self, action_dim: int) -> None:
        if self.model is not None:
            return
        self.model = _MLP(in_dim=4, out_dim=action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=float(self.lr))

    def reset_episode(self) -> None:
        self.last_state = None
        self.last_action = None

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        candidates = _candidate_offers(state, agent_id=self.agent_id, top_k=self.top_k_actions)
        self._ensure_model(action_dim=len(candidates))

        x = _state_features(scenario, self.agent_id, state)
        rng: np.random.Generator = state["rng"]
        if float(rng.random()) < float(self.epsilon):
            a = int(rng.integers(0, len(candidates)))
        else:
            with torch.no_grad():
                q = self.model(torch.from_numpy(x).to(self.device))  # type: ignore[operator]
                a = int(torch.argmax(q).item())

        self.last_state = x
        self.last_action = a
        return dict(candidates[a])

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        tf = float(state["time_fraction"])
        reservation = float(scenario.utilities[self.agent_id].reservation_utility)
        my_u = float(_self_u(scenario, self.agent_id, offer))
        threshold = float(max(reservation, 0.85 - 0.5 * tf))
        return my_u >= threshold

    def train_step(
        self,
        *,
        reward: float,
        next_state: Mapping[str, Any],
        done: bool,
        action_space_size: int,
    ) -> dict[str, float]:
        if self.model is None or self.optimizer is None:
            return {"loss": float("nan")}
        if self.last_state is None or self.last_action is None:
            return {"loss": float("nan")}

        # Adjust output head if action space size changed (rare if top_k fixed but dedupe differs).
        if self.model.net[-1].out_features != action_space_size:  # type: ignore[attr-defined]
            self.model = _MLP(in_dim=4, out_dim=action_space_size).to(self.device)
            self.optimizer = optim.Adam(self.model.parameters(), lr=float(self.lr))

        scenario: ScenarioSpec = next_state["scenario"]
        x2 = _state_features(scenario, self.agent_id, next_state)

        x = torch.from_numpy(self.last_state).to(self.device)
        q = self.model(x)
        q_sa = q[int(self.last_action)]

        with torch.no_grad():
            q_next = self.model(torch.from_numpy(x2).to(self.device))
            target = torch.tensor(float(reward), device=self.device)
            if not done:
                target = target + float(self.gamma) * torch.max(q_next)

        loss = (q_sa - target).pow(2)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # epsilon schedule
        self.epsilon = float(max(self.epsilon_min, self.epsilon * self.epsilon_decay))
        return {"loss": float(loss.item()), "epsilon": float(self.epsilon)}

