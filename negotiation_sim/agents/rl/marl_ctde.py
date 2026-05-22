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


def _local_features(scenario: ScenarioSpec, agent_id: str, state: Mapping[str, Any]) -> np.ndarray:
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


class _CentralCritic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class CTDEActorAgent(AgentBase):
    """
    Actor used in a CTDE setup (centralized critic in training, decentralized in execution).
    """

    top_k_actions: int = 30
    device: str = "cpu"
    actor: nn.Module | None = None

    # training-time stash
    last_logp: torch.Tensor | None = None
    last_local: torch.Tensor | None = None
    last_action_dim: int | None = None

    def _ensure(self, action_dim: int) -> None:
        if self.actor is not None:
            return
        self.actor = _Actor(3, action_dim).to(self.device)

    def reset_episode(self) -> None:
        self.last_logp = None
        self.last_local = None
        self.last_action_dim = None

    def propose(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        scenario: ScenarioSpec = state["scenario"]
        candidates = _candidate_offers(state, agent_id=self.agent_id, top_k=self.top_k_actions)
        self._ensure(action_dim=len(candidates))
        self.last_action_dim = len(candidates)

        local_np = _local_features(scenario, self.agent_id, state)
        local = torch.from_numpy(local_np).to(self.device)
        logits = self.actor(local)  # type: ignore[operator]
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        self.last_logp = dist.log_prob(a)
        self.last_local = local
        return dict(candidates[int(a.item())])

    def respond(self, state: Mapping[str, Any], offer: Mapping[str, Any]) -> bool:
        scenario: ScenarioSpec = state["scenario"]
        tf = float(state["time_fraction"])
        reservation = float(scenario.utilities[self.agent_id].reservation_utility)
        my_u = float(_self_u(scenario, self.agent_id, offer))
        threshold = float(max(reservation, 0.85 - 0.5 * tf))
        return my_u >= threshold


@dataclass
class CTDETrainer:
    """
    Minimal CTDE training helper:
    - shared centralized critic gets concatenated local features of all agents (fixed agent count per training run)
    - each agent has its own actor (decentralized execution)
    """

    agent_ids: list[str]
    lr: float = 1e-3
    gamma: float = 0.95
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    device: str = "cpu"

    critic: nn.Module | None = None
    opt: optim.Optimizer | None = None

    def _ensure(self) -> None:
        if self.critic is not None and self.opt is not None:
            return
        in_dim = 3 * len(self.agent_ids)
        self.critic = _CentralCritic(in_dim).to(self.device)
        self.opt = optim.Adam(self.critic.parameters(), lr=float(self.lr))

    def train_step(
        self,
        *,
        agents: Mapping[str, CTDEActorAgent],
        scenario: ScenarioSpec,
        next_state: Mapping[str, Any],
        rewards: Mapping[str, float],
        done: bool,
    ) -> dict[str, float]:
        self._ensure()
        assert self.critic is not None and self.opt is not None

        # Build centralized state from concatenated locals.
        locals_now = []
        for aid in self.agent_ids:
            local_np = _local_features(scenario, aid, next_state)
            locals_now.append(torch.from_numpy(local_np).to(self.device))
        s_central = torch.cat(locals_now, dim=0)

        with torch.no_grad():
            v_next = self.critic(s_central)

        losses = []
        entropies = []
        value_losses = []

        # Update each actor with shared critic baseline.
        for aid in self.agent_ids:
            ag = agents[aid]
            if ag.last_logp is None:
                continue

            r = torch.tensor(float(rewards.get(aid, 0.0)), device=self.device)
            target = r if done else (r + float(self.gamma) * v_next)
            v = self.critic(s_central)
            adv = target - v

            # entropy term (computed approximately from next_state local)
            logits = ag.actor(ag.last_local)  # type: ignore[operator]
            dist = torch.distributions.Categorical(logits=logits)
            entropy = dist.entropy().mean()

            policy_loss = -(ag.last_logp * adv.detach())
            value_loss = adv.pow(2)
            loss = policy_loss + float(self.value_coef) * value_loss - float(self.entropy_coef) * entropy

            losses.append(loss)
            entropies.append(entropy)
            value_losses.append(value_loss)

        if not losses:
            return {"loss": float("nan")}

        total_loss = torch.stack(losses).mean()
        self.opt.zero_grad()
        total_loss.backward()
        self.opt.step()

        return {
            "loss": float(total_loss.item()),
            "entropy": float(torch.stack(entropies).mean().item()) if entropies else float("nan"),
            "value_loss": float(torch.stack(value_losses).mean().item()) if value_losses else float("nan"),
        }

