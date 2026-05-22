from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from negotiation_sim.core.scenario import ScenarioSpec
from negotiation_sim.core.types import EpisodeResult, TraceEvent
from negotiation_sim.eval.metrics import (
    gini_coefficient,
    nash_distance,
    pareto_efficiency_score,
    social_welfare,
)


def default_run_dir(root: str | Path = "runs", *, name: str | None = None) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = name or ts
    return Path(root) / run_name


def _flatten_offer(offer: Mapping[str, Any] | None) -> dict[str, Any]:
    if not offer:
        return {}
    return {f"offer_{k}": v for k, v in offer.items()}


def write_run_artifacts(
    *,
    run_dir: str | Path,
    scenarios_by_id: Mapping[str, ScenarioSpec],
    episode_results: Iterable[EpisodeResult],
    trace_events: Iterable[TraceEvent],
) -> dict[str, Path]:
    run_dir = Path(run_dir)
    figures_dir = run_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Episodes table
    ep_rows: list[dict[str, Any]] = []
    for ep in episode_results:
        scenario = scenarios_by_id[ep.scenario_id]
        welfare = social_welfare(ep.utilities) if ep.agreement else 0.0
        gini = gini_coefficient(ep.utilities.values()) if ep.agreement else 0.0
        pareto = pareto_efficiency_score(scenario, ep.utilities) if ep.agreement else 0.0
        nash_d = nash_distance(scenario, ep.utilities) if ep.agreement else float("nan")

        row = {
            **asdict(ep),
            "social_welfare": float(welfare),
            "gini": float(gini),
            "pareto_efficiency": float(pareto),
            "nash_distance": float(nash_d),
        }
        row.update(_flatten_offer(ep.agreement_offer))
        # explode utilities to columns
        for aid, u in ep.utilities.items():
            row[f"u_{aid}"] = float(u)
        ep_rows.append(row)

    episodes_df = pd.DataFrame(ep_rows)
    episodes_path = run_dir / "episodes.csv"
    episodes_df.to_csv(episodes_path, index=False)

    # Offers/trace table
    tr_rows: list[dict[str, Any]] = []
    for ev in trace_events:
        row = asdict(ev)
        # explode offer values
        for k, v in ev.offer.items():
            row[f"offer_{k}"] = v
        # explode utilities
        for aid, u in ev.utilities.items():
            row[f"u_{aid}"] = float(u)
        tr_rows.append(row)

    offers_df = pd.DataFrame(tr_rows)
    offers_path = run_dir / "offers.csv"
    offers_df.to_csv(offers_path, index=False)

    # Summary aggregates with bootstrap CIs for key metrics
    summary = summarize_episodes(episodes_df)
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "run_dir": run_dir,
        "episodes_csv": episodes_path,
        "offers_csv": offers_path,
        "summary_json": summary_path,
        "figures_dir": figures_dir,
    }


def _bootstrap_ci(values: np.ndarray, *, n_boot: int = 500, alpha: float = 0.05, seed: int = 123) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    rng = np.random.default_rng(seed)
    means = []
    for _ in range(int(n_boot)):
        sample = rng.choice(values, size=values.size, replace=True)
        means.append(float(sample.mean()))
    means = np.asarray(means, dtype=float)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return {"mean": float(values.mean()), "ci_low": lo, "ci_high": hi}


def summarize_episodes(episodes_df: pd.DataFrame) -> dict[str, Any]:
    if episodes_df.empty:
        return {"note": "no episodes"}

    def _group_summary(df: pd.DataFrame) -> dict[str, Any]:
        agreement_rate = float(df["agreement"].mean())
        rounds = df.loc[df["agreement"] == True, "rounds"].to_numpy(dtype=float)  # noqa: E712
        welfare = df.loc[df["agreement"] == True, "social_welfare"].to_numpy(dtype=float)  # noqa: E712
        gini = df.loc[df["agreement"] == True, "gini"].to_numpy(dtype=float)  # noqa: E712
        pareto = df.loc[df["agreement"] == True, "pareto_efficiency"].to_numpy(dtype=float)  # noqa: E712
        nash_d = df.loc[df["agreement"] == True, "nash_distance"].to_numpy(dtype=float)  # noqa: E712

        return {
            "n_episodes": int(len(df)),
            "agreement_rate": agreement_rate,
            "rounds_ci": _bootstrap_ci(rounds),
            "social_welfare_ci": _bootstrap_ci(welfare),
            "gini_ci": _bootstrap_ci(gini),
            "pareto_efficiency_ci": _bootstrap_ci(pareto),
            "nash_distance_ci": _bootstrap_ci(nash_d),
        }

    summary: dict[str, Any] = {"overall": _group_summary(episodes_df)}
    group_cols = ["protocol", "info_condition", "deadline_type", "scenario_id"]
    grouped = episodes_df.groupby(group_cols, dropna=False)
    summary["by_group"] = {
        "columns": group_cols,
        "rows": [
            {"key": {c: k[i] for i, c in enumerate(group_cols)}, "stats": _group_summary(gdf)}
            for k, gdf in grouped
        ],
    }
    return summary


def write_markdown_report(run_dir: str | Path, *, artifacts: Mapping[str, Path]) -> Path:
    run_dir = Path(run_dir)
    p = run_dir / "report.md"
    rel = lambda x: os.fspath(Path(x).relative_to(run_dir))  # noqa: E731

    lines = [
        "## Multi-Agent Automatic Negotiation — Experiment Report",
        "",
        f"- **Run folder**: `{run_dir}`",
        f"- **Episodes**: `{rel(artifacts['episodes_csv'])}`",
        f"- **Offers/trace**: `{rel(artifacts['offers_csv'])}`",
        f"- **Summary metrics**: `{rel(artifacts['summary_json'])}`",
        "",
        "### Notes",
        "- `episodes.csv` is ideal for tables (agreement rate, rounds, welfare, fairness).",
        "- `offers.csv` supports trajectory/behavior plots (concession patterns over rounds).",
        "",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    return p

