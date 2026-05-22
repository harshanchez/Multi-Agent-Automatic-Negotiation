# Multi-Agent Automatic Negotiation (Python Simulator)

This project simulates **multi-agent automatic negotiation** using multiple protocols and agent strategies, and produces **research-paper-ready outputs** (CSVs + plots) that quantify:

- negotiation **efficiency** (rounds to agreement)
- agreement **quality** (utilities, social welfare)
- **fairness** (Gini coefficient)
- **optimality proxies** (Pareto efficiency score, Nash distance)
- **learning behavior** (RL/MARL training curves)

## What you get

- **Batch experiments** via `negotiation_sim/cli.py`:
  - writes `episodes.csv`, `offers.csv`, `summary.json`, plus figures in `runs/<run_name>/figures/`
- **Training runs** via `negotiation_sim/train.py`:
  - writes `training_<algo>.csv` and `learning_curve_<algo>.png`
- **Dashboard** via `app/streamlit_app.py`:
  - explore runs, preview tables, view figures, export a subset for your paper

## Setup (Windows PowerShell)

From the project folder:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run batch experiments (paper datasets + figures)

### Benchmark suite (covers protocols + info conditions + deadlines)

```bash
python -m negotiation_sim.cli --suite benchmark --episodes 30 --run-name demo_benchmark --lineup bayes,conceder
```

Artifacts will be created in:

- `runs/demo_benchmark/episodes.csv`
- `runs/demo_benchmark/offers.csv`
- `runs/demo_benchmark/summary.json`
- `runs/demo_benchmark/figures/*.png`
- `runs/demo_benchmark/report.md`

### Single scenario (quick sanity run)

```bash
python -m negotiation_sim.cli --suite single --episodes 50 --run-name demo_single --agents 2 --issues 3 --protocol alternating_offers --info incomplete --deadline hard --lineup hardliner,conceder
```

## Train learning agents (RL / MARL curves)

```bash
python -m negotiation_sim.train --algo q_learning --episodes 2000 --out runs/training
python -m negotiation_sim.train --algo dqn --episodes 2000 --out runs/training
python -m negotiation_sim.train --algo actor_critic --episodes 2000 --out runs/training
python -m negotiation_sim.train --algo ctde_marl --episodes 2000 --agents 3 --out runs/training
```

Outputs:
- `runs/training/training_<algo>.csv`
- `runs/training/learning_curve_<algo>.png`

## Dashboard (easy exploration + export)

```bash
streamlit run app/streamlit_app.py
```

Then open the Streamlit UI and choose a run under `runs/`.

## Tests

```bash
pytest -q
```

## How to use outputs in a research paper

### Recommended tables (from `episodes.csv`)

- **Agreement rate** by protocol / info condition / deadline
- **Rounds-to-agreement** mean with confidence intervals
- **Social welfare** mean with confidence intervals
- **Fairness** via Gini (lower is fairer)

### Recommended figures (auto-generated in `figures/`)

- `agreement_rate_by_deadline.png`: agreement probability across deadline types/protocols
- `rounds_distribution.png`: negotiation efficiency distribution
- `fairness_vs_welfare.png`: trade-off between efficiency/utility and fairness
- `concession_trajectories.png`: interpretable negotiation behavior over rounds

### Trace-level analysis (from `offers.csv`)

Use this file to plot:
- concession speed by agent type
- offer trajectories per issue (e.g., price over rounds)
- acceptance dynamics (which rounds end in agreement)

## Key modules

- `negotiation_sim/core/scenario.py`: scenario generator + benchmark suite
- `negotiation_sim/core/protocols/`: alternating offers, auction-like, mediated protocols
- `negotiation_sim/agents/`: heuristic + opponent-modeling + RL/MARL agents
- `negotiation_sim/eval/metrics.py`: Pareto/Nash/fairness/efficiency metrics
- `negotiation_sim/eval/reporting.py`: CSV/JSON/report writer
- `negotiation_sim/viz/plots.py`: Matplotlib/Seaborn plots

