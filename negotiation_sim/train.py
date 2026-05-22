from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from negotiation_sim.agents.rl.training import (
    TrainingConfig,
    train_actor_critic,
    train_ctde_marl,
    train_dqn,
    train_q_learning,
)
from negotiation_sim.core.scenario import generate_scenario
from negotiation_sim.core.types import DeadlineType, InfoCondition, ProtocolType
from negotiation_sim.viz.plots import plot_learning_curves


def main() -> int:
    ap = argparse.ArgumentParser(description="Train negotiation RL/MARL agents and export training curves.")
    ap.add_argument("--algo", choices=["q_learning", "dqn", "actor_critic", "ctde_marl"], default="q_learning")
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default="runs/training", help="Output folder.")
    ap.add_argument("--agents", type=int, default=2)
    ap.add_argument("--issues", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario = generate_scenario(
        scenario_id="TRAIN",
        protocol=ProtocolType.ALTERNATING_OFFERS,
        info_condition=InfoCondition.INCOMPLETE,
        deadline_type=DeadlineType.HARD,
        n_agents=int(args.agents),
        n_issues=int(args.issues),
        seed=int(args.seed),
    )

    cfg = TrainingConfig(episodes=int(args.episodes), seed=int(args.seed))

    if args.algo == "q_learning":
        _, df = train_q_learning(scenario=scenario, learner_id=scenario.agent_ids[0], config=cfg)
    elif args.algo == "dqn":
        _, df = train_dqn(scenario=scenario, learner_id=scenario.agent_ids[0], config=cfg)
    elif args.algo == "actor_critic":
        _, df = train_actor_critic(scenario=scenario, learner_id=scenario.agent_ids[0], config=cfg)
    else:
        _, df = train_ctde_marl(scenario=scenario, config=cfg)

    csv_path = out_dir / f"training_{args.algo}.csv"
    df.to_csv(csv_path, index=False)

    fig_path = out_dir / f"learning_curve_{args.algo}.png"
    plot_learning_curves(df, out_path=fig_path)

    print(f"Wrote: {csv_path}")
    print(f"Wrote: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

