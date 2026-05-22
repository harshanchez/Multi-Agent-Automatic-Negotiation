from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from negotiation_sim.agents.base import AgentBase
from negotiation_sim.agents.rl.q_learning import _candidate_offers, _self_u
from negotiation_sim.core.scenario import ScenarioSpec


def _features(scenario: ScenarioSpec, agent_id: str, state: Mapping[str, Any]) -> np.ndarray:
    tf = float(state["time_fraction"])
    cur = state.get("current_offer")
    cur_u = float(_self_u(scenario, agent_id, cur)) if cur else 0.0
    reservation = float(scenario.utilities[agent_id].reservation_utility)
    return np.asarray([tf, cur_u, reservation], dtype=np.float32)


class _Actor(nn.Module):
    def __init__(self, in_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class ActorCriticNegotiationAgent(AgentBase):
    """
    Minimal on-policy Actor-Critic (A2C-style) for offer selection.
    Intended for showcasing learning curves rather than SOTA performance.
    """

    top_k_actions: int = 40
    lr: float = 1e-3
    gamma: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    device: str = "cpu"

    actor: nn.Module | None = None
    critic: nn.Module | None = None
    opt: optim.Optimizer | None = None

    last_logp: torch.Tensor | None = None
    last_value: torch.Tensor | None = None
    last_action_space_size: int | None = None

    def _ensure(self, action_dim: int) -> None:
        if self.actor is not None and self.critic is not None and self.opt is not None:
            return
        self.actor = _Actor(3, action_dim).to(self.device)
        self.critic = _Critic(3).to(self.device)
        self.opt = optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=float(self.lr))

    def reset_episode(self) -> None:
        self.last_logp = None
        self.last_value = None
        self.last_action_space_size = None

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        candidates = _candidate_offers(state, agent_id=self.agent_id, top_k=self.top_k_actions)
        self._ensure(action_dim=len(candidates))
        self.last_action_space_size = len(candidates)

        x_np = _features(scenario, self.agent_id, state)
        x = torch.from_numpy(x_np).to(self.device)
        logits = self.actor(x)  # type: ignore[operator]
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        self.last_logp = dist.log_prob(a)
        self.last_value = self.critic(x)  # type: ignore[operator]
        return dict(candidates[int(a.item())])

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        tf = float(state["time_fraction"])
        reservation = float(scenario.utilities[self.agent_id].reservation_utility)
        my_u = float(_self_u(scenario, self.agent_id, offer))
        threshold = float(max(reservation, 0.85 - 0.5 * tf))
        return my_u >= threshold

    def train_step(self, *, reward: float, next_state: Mapping[str, Any], done: bool) -> dict[str, float]:
        if self.actor is None or self.critic is None or self.opt is None:
            return {"loss": float("nan")}
        if self.last_logp is None or self.last_value is None:
            return {"loss": float("nan")}

        scenario: ScenarioSpec = next_state["scenario"]
        x2 = torch.from_numpy(_features(scenario, self.agent_id, next_state)).to(self.device)
        with torch.no_grad():
            v2 = self.critic(x2)  # type: ignore[operator]
            target = torch.tensor(float(reward), device=self.device)
            if not done:
                target = target + float(self.gamma) * v2

        advantage = target - self.last_value
        policy_loss = -(self.last_logp * advantage.detach())

        # encourage exploration
        logits = self.actor(x2)  # type: ignore[operator]
        dist = torch.distributions.Categorical(logits=logits)
        entropy = dist.entropy().mean()

        value_loss = advantage.pow(2)
        loss = policy_loss + float(self.value_coef) * value_loss - float(self.entropy_coef) * entropy

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        return {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
        }

