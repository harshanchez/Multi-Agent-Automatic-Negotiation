from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from negotiation_sim.agents.heuristics import (
    BoulwareAgent,
    ConcederAgent,
    HardlinerAgent,
    RandomAgent,
    TitForTatAgent,
)
from negotiation_sim.agents.opponent_model import BayesianOpponentModelAgent
from negotiation_sim.core.scenario import benchmark_suite, generate_scenario
from negotiation_sim.core.simulator import run_episode
from negotiation_sim.core.types import DeadlineType, InfoCondition, ProtocolType
from negotiation_sim.eval.reporting import default_run_dir, write_markdown_report, write_run_artifacts
from negotiation_sim.viz.plots import (
    plot_agreement_rate_by_deadline,
    plot_concession_trajectories,
    plot_fairness_vs_welfare,
    plot_rounds_distribution,
)


def _build_agent(agent_type: str, *, agent_id: str):
    agent_type = agent_type.lower().strip()
    if agent_type == "random":
        return RandomAgent(agent_id=agent_id)
    if agent_type == "hardliner":
        return HardlinerAgent(agent_id=agent_id)
    if agent_type == "conceder":
        return ConcederAgent(agent_id=agent_id)
    if agent_type == "boulware":
        return BoulwareAgent(agent_id=agent_id)
    if agent_type in {"tft", "titfortat"}:
        return TitForTatAgent(agent_id=agent_id)
    if agent_type in {"bayes", "opponent_model"}:
        return BayesianOpponentModelAgent(agent_id=agent_id)
    raise ValueError(f"Unknown agent type: {agent_type}")


def _make_agents(agent_ids: list[str], *, lineup: list[str]):
    if not lineup:
        raise ValueError("Lineup must contain at least one agent type.")

    # Make benchmark runs ergonomic: if lineup shorter than agent count, repeat cyclically.
    n = len(agent_ids)
    if len(lineup) == 1:
        lineup = lineup * n
    elif len(lineup) < n:
        lineup = [lineup[i % len(lineup)] for i in range(n)]
    elif len(lineup) > n:
        lineup = lineup[:n]
    return {aid: _build_agent(t, agent_id=aid) for aid, t in zip(agent_ids, lineup, strict=True)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Agent Automatic Negotiation simulator (batch runs).")
    ap.add_argument("--run-name", default=None, help="Folder name under runs/ (default: timestamp).")
    ap.add_argument("--episodes", type=int, default=30, help="Episodes per scenario.")
    ap.add_argument(
        "--suite",
        choices=["benchmark", "single"],
        default="benchmark",
        help="Use benchmark suite or a single scenario.",
    )
    ap.add_argument("--protocol", default="alternating_offers", help="single-suite protocol")
    ap.add_argument("--info", default="incomplete", help="single-suite info condition")
    ap.add_argument("--deadline", default="hard", help="single-suite deadline type")
    ap.add_argument("--agents", type=int, default=2, help="single-suite number of agents")
    ap.add_argument("--issues", type=int, default=3, help="single-suite number of issues")
    ap.add_argument(
        "--lineup",
        default="bayes,conceder",
        help="Comma-separated agent types for A1,A2,... (or single type applied to all).",
    )
    ap.add_argument(
        "--protocol-filter",
        default="alternating_offers",
        help="Comma-separated protocols to include when suite=benchmark (default only implemented protocol).",
    )
    ap.add_argument(
        "--info-filter",
        default="",
        help=(
            "Comma-separated info conditions to include when suite=benchmark. "
            "Examples: complete  |  complete,uncertain  |  (empty=all)."
        ),
    )
    ap.add_argument("--seed", type=int, default=123, help="Random seed.")
    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))
    run_dir = default_run_dir(name=args.run_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "benchmark":
        scenarios = benchmark_suite(seed=int(args.seed), n=50)
        allowed = {p.strip() for p in str(args.protocol_filter).split(",") if p.strip()}
        scenarios = [s for s in scenarios if s.protocol.value in allowed]
        allowed_info = {x.strip() for x in str(args.info_filter).split(",") if x.strip()}
        if allowed_info:
            scenarios = [s for s in scenarios if s.info_condition.value in allowed_info]
    else:
        scenario = generate_scenario(
            scenario_id="SINGLE",
            protocol=ProtocolType(str(args.protocol)),
            info_condition=InfoCondition(str(args.info)),
            deadline_type=DeadlineType(str(args.deadline)),
            n_agents=int(args.agents),
            n_issues=int(args.issues),
            seed=int(args.seed),
        )
        scenarios = [scenario]

    scenarios_by_id = {s.scenario_id: s for s in scenarios}

    episode_results = []
    trace_events = []

    lineup = [x.strip() for x in str(args.lineup).split(",") if x.strip()]
    for scenario in scenarios:
        for e in range(int(args.episodes)):
            ep_seed = int(rng.integers(0, 2**31 - 1))
            ep_id = f"{scenario.scenario_id}_E{e+1:04d}"
            agents = _make_agents(scenario.agent_ids, lineup=lineup)
            try:
                result, trace = run_episode(scenario=scenario, agents=agents, episode_id=ep_id, seed=ep_seed)
            except NotImplementedError:
                continue
            episode_results.append(result)
            trace_events.extend(trace)

    artifacts = write_run_artifacts(
        run_dir=run_dir,
        scenarios_by_id=scenarios_by_id,
        episode_results=episode_results,
        trace_events=trace_events,
    )

    episodes_df = pd.read_csv(artifacts["episodes_csv"])
    offers_df = pd.read_csv(artifacts["offers_csv"])
    figs = artifacts["figures_dir"]

    plot_agreement_rate_by_deadline(episodes_df, out_path=figs / "agreement_rate_by_deadline.png")
    plot_rounds_distribution(episodes_df, out_path=figs / "rounds_distribution.png")
    plot_fairness_vs_welfare(episodes_df, out_path=figs / "fairness_vs_welfare.png")
    plot_concession_trajectories(offers_df, out_path=figs / "concession_trajectories.png")

    write_markdown_report(run_dir, artifacts=artifacts)
    print(f"Wrote run artifacts to: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

