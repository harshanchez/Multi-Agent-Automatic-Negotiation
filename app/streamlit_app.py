from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import streamlit as st


def _list_runs(runs_root: Path) -> list[Path]:
    if not runs_root.exists():
        return []
    return sorted([p for p in runs_root.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True)


def _copy_selected(run_dir: Path, dest_dir: Path, *, include_csv: bool, include_figures: bool, include_summary: bool) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if include_csv:
        for name in ["episodes.csv", "offers.csv"]:
            src = run_dir / name
            if src.exists():
                shutil.copy2(src, dest_dir / name)
    if include_summary:
        src = run_dir / "summary.json"
        if src.exists():
            shutil.copy2(src, dest_dir / "summary.json")
        src = run_dir / "report.md"
        if src.exists():
            shutil.copy2(src, dest_dir / "report.md")
    if include_figures:
        figs = run_dir / "figures"
        if figs.exists():
            dest_figs = dest_dir / "figures"
            dest_figs.mkdir(parents=True, exist_ok=True)
            for img in figs.glob("*.png"):
                shutil.copy2(img, dest_figs / img.name)


st.set_page_config(page_title="Multi-Agent Negotiation Dashboard", layout="wide")
st.title("Multi-Agent Automatic Negotiation — Dashboard")

runs_root = Path("runs")
runs = _list_runs(runs_root)

with st.sidebar:
    st.header("Run selection")
    if not runs:
        st.info("No runs found yet. Generate one by running `python -m negotiation_sim.cli` first.")
        st.stop()

    run_name = st.selectbox("Choose a run folder", [p.name for p in runs])
    run_dir = runs_root / run_name

    st.divider()
    st.header("Export")
    export_name = st.text_input("Export folder name", value=f"export_{run_name}")
    include_csv = st.checkbox("Include CSVs", value=True)
    include_figures = st.checkbox("Include figures", value=True)
    include_summary = st.checkbox("Include summary/report", value=True)
    if st.button("Export selection"):
        dest = runs_root / export_name
        _copy_selected(run_dir, dest, include_csv=include_csv, include_figures=include_figures, include_summary=include_summary)
        st.success(f"Exported to `{dest}`")


episodes_path = run_dir / "episodes.csv"
offers_path = run_dir / "offers.csv"
summary_path = run_dir / "summary.json"
figs_dir = run_dir / "figures"

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Key metrics (overall)")
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        overall = summary.get("overall", {})
        st.json(overall)
    else:
        st.warning("summary.json not found.")

with col2:
    st.subheader("Episodes preview")
    if episodes_path.exists():
        episodes_df = pd.read_csv(episodes_path)
        st.dataframe(episodes_df.head(50), use_container_width=True)
    else:
        st.warning("episodes.csv not found.")

st.divider()
st.subheader("Filters")
if episodes_path.exists():
    df = pd.read_csv(episodes_path)
    protos = sorted(df["protocol"].dropna().unique().tolist())
    infos = sorted(df["info_condition"].dropna().unique().tolist())
    deadlines = sorted(df["deadline_type"].dropna().unique().tolist())

    f1, f2, f3 = st.columns(3)
    with f1:
        sel_p = st.multiselect("Protocol", protos, default=protos)
    with f2:
        sel_i = st.multiselect("Info condition", infos, default=infos)
    with f3:
        sel_d = st.multiselect("Deadline type", deadlines, default=deadlines)

    fdf = df[df["protocol"].isin(sel_p) & df["info_condition"].isin(sel_i) & df["deadline_type"].isin(sel_d)]
    st.write(f"Filtered episodes: **{len(fdf)}**")
    st.dataframe(fdf.describe(include="all"), use_container_width=True)

st.divider()
st.subheader("Figures")
if figs_dir.exists():
    imgs = sorted(figs_dir.glob("*.png"))
    if not imgs:
        st.info("No figures found in this run.")
    else:
        cols = st.columns(2)
        for i, img in enumerate(imgs):
            with cols[i % 2]:
                st.caption(img.name)
                st.image(str(img), use_container_width=True)
else:
    st.info("No figures directory found.")

st.divider()
st.subheader("Offer trace preview")
if offers_path.exists():
    offers_df = pd.read_csv(offers_path)
    st.dataframe(offers_df.head(50), use_container_width=True)
else:
    st.warning("offers.csv not found.")

