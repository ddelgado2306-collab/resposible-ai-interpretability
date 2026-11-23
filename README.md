# responsible-ai-interpretability
Team 11, Foundations of Responsible AI at CMU. Technical project: *When Does Interpretability Come at a Cost?*

## Running it

Run from the repository root:

```bash
uv sync
uv run python -m pytest -q
uv run python -m src.validation
uv run python -m experiments.run_experiments --first-seed 100 --seeds 1 --samples 1000 --budget 0 --jobs 1 --noises 0 --output results/smoke.csv
uv run python -m experiments.select_model --results results/smoke.csv
uv run python -m experiments.run_experiments --output results/experiments_corrected.csv
uv run python -m experiments.select_model --results results/experiments_corrected.csv --tolerance 0.02
```

The full experiment preserves the agreed defaults: four structures, three label-noise levels, ten seeds, 10,000 samples, five models, and 30 hyperparameter candidates per model. The pilot uses different seeds; `--budget 0` is only for a quick pipeline check. The full grid is computationally expensive.

Each seed controls the features, clean label draws, label flips, stratified splits, hyperparameter sampling, and model randomness. Splits are stratified on **clean labels**, ensuring exactly the same observations are assigned to train/validation/test at 0%, 10%, and 20% label noise for a given seed and structure. Only the noisy labels change; test AUC is reported against both noisy and original clean labels.

Results are written to `results/` (Git-ignored). The experiment output contains individual model runs, the matching `*_summary.csv` contains mean AUC, paired XGBoost gaps and confidence intervals, and `*_selection.csv` contains per-scenario selections. Regenerate these outputs after changing the data-generation or splitting procedure; do not combine them with previous runs.

## Interpretability assumption

The interpretable-first selection policy uses the **assumed**, fixed order `logistic -> tree -> ebm -> ebm_pairwise`, falling back to `xgboost`. This reflects our chosen constraints (e.g. tree depth no greater than four, EBM with zero or at most ten pairwise terms), **not** a universal or human-validated ranking of interpretability. Logistic regression here means a linear model after standardization; a highly branched tree or EBM may still be difficult for a person to understand.

`n_terms` is model-specific: nonzero coefficients for logistic regression, leaves for a decision tree, additive functions for EBM, and total leaves across XGBoost trees. `interaction_order` is the order of EBM terms or an upper bound derived from tree depth. **Neither metric is comparable across model families**, so we report them per fitted model but do not average or combine them into a single interpretability score.

## Model selection and test evaluation

For each seed, structure, and noise level, select the first model in the assumed ladder whose **validation** AUC is within `tolerance` (default `0.02`) of XGBoost's validation AUC; otherwise use XGBoost. The test set is used only after selection. The test criterion is `AUC_XGBoost,test - AUC_selected,test <= tolerance`.

Selection summaries report both the fraction of runs choosing an interpretable model (`interpretable_share`) and the fraction **of those interpretable selections** that meet the tolerance on the held-out test set (`test_pass_rate`). `test_pass_rate_clean` measures the same condition with clean test labels. If no interpretable model is selected, these conditional rates are undefined (NaN), not 100%. This avoids counting an XGBoost fallback as a successful interpretable selection. Test-set success rates are descriptive, not statistical guarantees of future performance.


# Final run parameters

Parameter	| Final configuration
Samples per dataset |	10,000
Seeds |	10
Structures |	4
Label-noise levels	| 0%, 10%, 20%
Models |	5 configurations
Hyperparameter budget |	30 candidates
Selection tolerance |	0.02 AUC
Data splits |	Fixed across noise levels