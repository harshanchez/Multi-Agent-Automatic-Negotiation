from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from negotiation_sim.agents.heuristics import ConcederAgent
from negotiation_sim.agents.rl.actor_critic import ActorCriticNegotiationAgent
from negotiation_sim.agents.rl.dqn import DQNNegotiationAgent
from negotiation_sim.agents.rl.marl_ctde import CTDEActorAgent, CTDETrainer
from negotiation_sim.agents.rl.q_learning import QLearningNegotiationAgent, _candidate_offers
from negotiation_sim.core.scenario import ScenarioSpec, enumerate_outcomes


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 2000
    eval_every: int = 100
    seed: int = 123
    time_cost: float = 0.01
    failure_penalty: float = 0.1


def _run_learning_episode(
    *,
    scenario: ScenarioSpec,
    learner_id: str,
    learner: Any,
    opponent: Any,
    rng: np.random.Generator,
    time_cost: float,
    failure_penalty: float,
) -> dict[str, float]:
    """
    Custom alternating-offers loop with hooks for different learner types.
    Returns episode metrics.
    """

    outcomes = list(enumerate_outcomes(scenario.issues))
    offer_history: list[dict[str, Any]] = []
    current_offer: dict[str, Any] | None = None
    agreement = False
    rounds = 0
    reward_total = 0.0
    final_u = 0.0

    if hasattr(learner, "reset_episode"):
        learner.reset_episode()

    max_rounds = int(scenario.max_rounds)
    for round_idx in range(max_rounds):
        rounds = round_idx + 1
        proposer_id = scenario.agent_ids[round_idx % len(scenario.agent_ids)]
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

        if proposer_id == learner_id:
            candidates = _candidate_offers(state, agent_id=learner_id, top_k=getattr(learner, "top_k_actions", 30))
            offer = dict(learner.propose(state))
            current_offer = offer
            offer_history.append(offer)

            accepted = bool(opponent.respond(state, offer))
            if accepted:
                agreement = True
                final_u = float(scenario.utilities[learner_id].utility(offer))
                reward = final_u - time_cost * rounds
                reward_total += reward
                # update learner
                if isinstance(learner, QLearningNegotiationAgent):
                    learner.observe_transition(
                        next_state={**state, "current_offer": offer, "offer_history": offer_history},
                        reward=reward,
                        done=True,
                        action_space_size=len(candidates),
                    )
                elif isinstance(learner, DQNNegotiationAgent):
                    learner.train_step(
                        reward=reward,
                        next_state={**state, "current_offer": offer, "offer_history": offer_history},
                        done=True,
                        action_space_size=len(candidates),
                    )
                elif isinstance(learner, ActorCriticNegotiationAgent):
                    learner.train_step(
                        reward=reward,
                        next_state={**state, "current_offer": offer, "offer_history": offer_history},
                        done=True,
                    )
                break
            else:
                reward = -time_cost
                reward_total += reward
                if isinstance(learner, QLearningNegotiationAgent):
                    learner.observe_transition(
                        next_state={**state, "current_offer": offer, "offer_history": offer_history},
                        reward=reward,
                        done=False,
                        action_space_size=len(candidates),
                    )
                elif isinstance(learner, DQNNegotiationAgent):
                    learner.train_step(
                        reward=reward,
                        next_state={**state, "current_offer": offer, "offer_history": offer_history},
                        done=False,
                        action_space_size=len(candidates),
                    )
                elif isinstance(learner, ActorCriticNegotiationAgent):
                    learner.train_step(
                        reward=reward,
                        next_state={**state, "current_offer": offer, "offer_history": offer_history},
                        done=False,
                    )
        else:
            offer = dict(opponent.propose(state))
            current_offer = offer
            offer_history.append(offer)
            # learner responds (but we don't update from response in this minimal loop)
            if bool(learner.respond(state, offer)):
                agreement = True
                final_u = float(scenario.utilities[learner_id].utility(offer))
                reward_total += final_u - time_cost * rounds
                break

    if not agreement:
        reward_total -= float(failure_penalty)

    return {"agreement": float(agreement), "rounds": float(rounds), "reward": float(reward_total), "final_u": float(final_u)}


def train_q_learning(
    *, scenario: ScenarioSpec, learner_id: str, config: TrainingConfig = TrainingConfig()
) -> tuple[QLearningNegotiationAgent, pd.DataFrame]:
    rng = np.random.default_rng(int(config.seed))
    learner = QLearningNegotiationAgent(agent_id=learner_id, time_cost=float(config.time_cost))
    opponent = ConcederAgent(agent_id=[a for a in scenario.agent_ids if a != learner_id][0])

    rows = []
    for ep in range(int(config.episodes)):
        m = _run_learning_episode(
            scenario=scenario,
            learner_id=learner_id,
            learner=learner,
            opponent=opponent,
            rng=rng,
            time_cost=float(config.time_cost),
            failure_penalty=float(config.failure_penalty),
        )
        rows.append({"episode": ep + 1, "algo": "q_learning", **m})
    return learner, pd.DataFrame(rows)


def train_dqn(
    *, scenario: ScenarioSpec, learner_id: str, config: TrainingConfig = TrainingConfig()
) -> tuple[DQNNegotiationAgent, pd.DataFrame]:
    rng = np.random.default_rng(int(config.seed))
    learner = DQNNegotiationAgent(agent_id=learner_id)
    opponent = ConcederAgent(agent_id=[a for a in scenario.agent_ids if a != learner_id][0])

    rows = []
    for ep in range(int(config.episodes)):
        m = _run_learning_episode(
            scenario=scenario,
            learner_id=learner_id,
            learner=learner,
            opponent=opponent,
            rng=rng,
            time_cost=float(config.time_cost),
            failure_penalty=float(config.failure_penalty),
        )
        rows.append({"episode": ep + 1, "algo": "dqn", **m, "epsilon": float(getattr(learner, "epsilon", np.nan))})
    return learner, pd.DataFrame(rows)


def train_actor_critic(
    *, scenario: ScenarioSpec, learner_id: str, config: TrainingConfig = TrainingConfig()
) -> tuple[ActorCriticNegotiationAgent, pd.DataFrame]:
    rng = np.random.default_rng(int(config.seed))
    learner = ActorCriticNegotiationAgent(agent_id=learner_id)
    opponent = ConcederAgent(agent_id=[a for a in scenario.agent_ids if a != learner_id][0])

    rows = []
    for ep in range(int(config.episodes)):
        m = _run_learning_episode(
            scenario=scenario,
            learner_id=learner_id,
            learner=learner,
            opponent=opponent,
            rng=rng,
            time_cost=float(config.time_cost),
            failure_penalty=float(config.failure_penalty),
        )
        rows.append({"episode": ep + 1, "algo": "actor_critic", **m})
    return learner, pd.DataFrame(rows)


def train_ctde_marl(
    *, scenario: ScenarioSpec, config: TrainingConfig = TrainingConfig()
) -> tuple[dict[str, CTDEActorAgent], pd.DataFrame]:
    rng = np.random.default_rng(int(config.seed))
    agents = {aid: CTDEActorAgent(agent_id=aid) for aid in scenario.agent_ids}
    trainer = CTDETrainer(agent_ids=list(scenario.agent_ids))

    outcomes = list(enumerate_outcomes(scenario.issues))
    rows = []
    max_rounds = int(scenario.max_rounds)

    for ep in range(int(config.episodes)):
        for a in agents.values():
            a.reset_episode()
        offer_history: list[dict[str, Any]] = []
        current_offer: dict[str, Any] | None = None
        agreement = False
        rounds = 0

        for round_idx in range(max_rounds):
            rounds = round_idx + 1
            proposer_id = scenario.agent_ids[round_idx % len(scenario.agent_ids)]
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

            offer = dict(agents[proposer_id].propose(state))
            current_offer = offer
            offer_history.append(offer)

            accepted_by = None
            for rid in scenario.agent_ids:
                if rid == proposer_id:
                    continue
                if agents[rid].respond(state, offer):
                    accepted_by = rid
                    break
            if accepted_by is not None:
                agreement = True
                break

        # terminal reward: each agent gets its own utility if agreement else -penalty
        rewards = {}
        for aid in scenario.agent_ids:
            if agreement and current_offer is not None:
                rewards[aid] = float(scenario.utilities[aid].utility(current_offer)) - float(config.time_cost) * rounds
            else:
                rewards[aid] = -float(config.failure_penalty)

        trainer_metrics = trainer.train_step(
            agents=agents,
            scenario=scenario,
            next_state={
                "scenario": scenario,
                "time_fraction": 1.0,
                "current_offer": current_offer,
                "offer_history": offer_history,
                "rng": rng,
                "outcomes": outcomes,
            },
            rewards=rewards,
            done=True,
        )

        rows.append(
            {
                "episode": ep + 1,
                "algo": "ctde_marl",
                "agreement": float(agreement),
                "rounds": float(rounds),
                "reward": float(np.mean(list(rewards.values()))),
                **trainer_metrics,
            }
        )

    return agents, pd.DataFrame(rows)

