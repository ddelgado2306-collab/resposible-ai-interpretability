# resposible-ai-interpretability
Team 11 project for Fundamentals of Responsible AI in CMU. Technical Project: When Does Interpretability Come at a Cost?

## Running it

From the repo root (use `-m`, running the files directly can't find `src`):

```bash
uv sync
uv run python -m pytest
uv run python -m src.validation          # prevalence, logit variance and oracle AUC per scenario
uv run python -m experiments.run_experiments --first-seed 100 --seeds 5 --output results/pilot.csv   # pilot
uv run python -m experiments.run_experiments   # main grid: 4 structures x 3 noise levels x 10 seeds
uv run python -m experiments.select_model      # interpretable-first selection rule on those results
```

Results go to `results/` (gitignored): one row per run, plus `*_summary.csv` with mean AUC, gaps to XGBoost and 95% CIs. `--budget 0` skips tuning for quick checks.

Each seed controls the feature sample, the label draws and flips, the train/val/test split, the random-search configs and model randomness. The generating function for each structure is the same across seeds.
