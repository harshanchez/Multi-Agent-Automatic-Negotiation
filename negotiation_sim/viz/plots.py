from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_agreement_rate_by_deadline(episodes_df: pd.DataFrame, *, out_path: str | Path) -> None:
    out_path = Path(out_path)
    sns.set_theme(style="whitegrid")
    df = episodes_df.copy()
    df["agreement_rate"] = df["agreement"].astype(float)
    g = df.groupby(["deadline_type", "protocol"], dropna=False)["agreement_rate"].mean().reset_index()

    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=g, x="deadline_type", y="agreement_rate", hue="protocol")
    plt.ylim(0, 1)
    plt.title("Agreement Rate by Deadline Type and Protocol")
    plt.ylabel("Agreement Rate")
    plt.xlabel("Deadline Type")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_rounds_distribution(episodes_df: pd.DataFrame, *, out_path: str | Path) -> None:
    out_path = Path(out_path)
    sns.set_theme(style="whitegrid")
    df = episodes_df[episodes_df["agreement"] == True].copy()  # noqa: E712
    if df.empty:
        return

    # KDE can fail on tiny or zero-variance samples (singular covariance).
    kde_ok = df["rounds"].nunique(dropna=True) >= 2 and len(df) >= 5

    plt.figure(figsize=(8, 4.5))
    sns.histplot(data=df, x="rounds", hue="protocol", bins=20, kde=bool(kde_ok), element="step")
    plt.title("Rounds to Agreement (Distribution)")
    plt.xlabel("Rounds")
    plt.ylabel("Count")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_fairness_vs_welfare(episodes_df: pd.DataFrame, *, out_path: str | Path) -> None:
    out_path = Path(out_path)
    sns.set_theme(style="whitegrid")
    df = episodes_df[episodes_df["agreement"] == True].copy()  # noqa: E712
    if df.empty:
        return

    plt.figure(figsize=(8, 4.5))
    sns.scatterplot(
        data=df,
        x="social_welfare",
        y="gini",
        hue="protocol",
        style="deadline_type",
        alpha=0.8,
    )
    plt.title("Fairness vs Social Welfare")
    plt.xlabel("Social Welfare (sum of utilities)")
    plt.ylabel("Gini (0=fair, 1=unequal)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_concession_trajectories(offers_df: pd.DataFrame, *, out_path: str | Path) -> None:
    """
    Plots proposer self-utility over rounds, aggregated.
    Requires columns: round_idx, proposer_id, and u_<proposer_id> (varies).
    """

    out_path = Path(out_path)
    sns.set_theme(style="whitegrid")
    if offers_df.empty:
        return

    # Compute proposer self utility per trace event.
    rows = []
    for _, r in offers_df.iterrows():
        proposer = r["proposer_id"]
        col = f"u_{proposer}"
        if col in offers_df.columns:
            rows.append(
                {
                    "round_idx": int(r["round_idx"]),
                    "protocol": r["protocol"],
                    "deadline_type": r["deadline_type"],
                    "proposer_id": proposer,
                    "proposer_utility": float(r[col]),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return

    plt.figure(figsize=(9, 5))
    sns.lineplot(
        data=df,
        x="round_idx",
        y="proposer_utility",
        hue="protocol",
        style="deadline_type",
        estimator="mean",
        errorbar=("ci", 95),
    )
    plt.title("Concession Trajectories (Proposer Self-Utility Over Rounds)")
    plt.xlabel("Round")
    plt.ylabel("Proposer Utility")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()


def plot_learning_curves(training_df: pd.DataFrame, *, out_path: str | Path) -> None:
    """
    Expects columns: episode, reward, agreement, algo.
    """

    out_path = Path(out_path)
    sns.set_theme(style="whitegrid")
    if training_df.empty:
        return

    df = training_df.copy()
    df["episode"] = df["episode"].astype(int)

    plt.figure(figsize=(9, 5))
    sns.lineplot(data=df, x="episode", y="reward", hue="algo", estimator="mean", errorbar=("ci", 95))
    plt.title("Learning Curve (Reward vs Episode)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()

