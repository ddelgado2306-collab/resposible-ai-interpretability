import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import t

from src.data_generator import generate_dataset, split_indices
from src.evaluation import evaluate_model
from src.models import MODELS
from src.validation import STRESS_STRUCTURES, STRUCTURES


def run_scenario(seed, structure, noise, n_samples, models, budget):
	data = generate_dataset(structure=structure, n_samples=n_samples, label_noise=noise, seed=seed)
	splits = split_indices(data["y_clean"], seed=seed)
	return [{"seed": seed, "structure": structure, "label_noise": noise, **evaluate_model(name, data, splits, seed, budget)} for name in models]


# main runs use seeds 0-9, the pilot uses 100-104 (first_seed=100, seeds=5) so they never overlap
def run_experiments(seeds=10, n_samples=10000, structures=STRUCTURES, noises=(0.0, 0.1, 0.2), models=MODELS, budget=30, first_seed=0, jobs=-1):
	scenarios = [(seed, structure, noise) for seed in range(first_seed, first_seed + seeds) for structure in structures for noise in noises]
	# one process per (seed, structure, noise); the tuned EBM-pairs search is slow otherwise
	runs = Parallel(n_jobs=jobs)(delayed(run_scenario)(*scenario, n_samples, models, budget) for scenario in scenarios)
	results = pd.DataFrame([row for rows in runs for row in rows])
	baseline = results.loc[results["model"] == "xgboost", ["seed", "structure", "label_noise", "test_auc", "test_auc_clean"]]
	baseline = baseline.rename(columns={"test_auc": "xgboost_auc", "test_auc_clean": "xgboost_auc_clean"})
	results = results.merge(baseline, on=["seed", "structure", "label_noise"], how="left")
	results["gap_xgboost"] = results["xgboost_auc"] - results["test_auc"]
	results["gap_xgboost_clean"] = results["xgboost_auc_clean"] - results["test_auc_clean"]
	return results


def summarize(results):
	summary = results.groupby(["structure", "label_noise", "model"]).agg(
		auc_mean=("test_auc", "mean"), auc_std=("test_auc", "std"),
		gap_mean=("gap_xgboost", "mean"), gap_std=("gap_xgboost", "std"),
		gap_clean_mean=("gap_xgboost_clean", "mean"), gap_clean_std=("gap_xgboost_clean", "std"), n=("test_auc", "size")
	)
	margin = t.ppf(0.975, summary["n"] - 1) / np.sqrt(summary["n"])
	summary["auc_ci95"] = summary["auc_std"] * margin
	summary["gap_ci95"] = summary["gap_std"] * margin
	summary["gap_clean_ci95"] = summary["gap_clean_std"] * margin
	return summary.reset_index()


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--seeds", type=int, default=10)
	parser.add_argument("--first-seed", type=int, default=0, help="0 for the main runs, 100 for the pilot")
	parser.add_argument("--samples", type=int, default=10000)
	parser.add_argument("--structures", nargs="+", choices=STRUCTURES + STRESS_STRUCTURES, default=STRUCTURES)
	parser.add_argument("--noises", nargs="+", type=float, default=[0.0, 0.1, 0.2])
	parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
	parser.add_argument("--budget", type=int, default=30, help="random-search configs per model (0 = default settings)")
	parser.add_argument("--jobs", type=int, default=-1, help="scenarios run in parallel (-1 = all cores)")
	parser.add_argument("--output", type=Path, default=Path("results/experiments.csv"))
	args = parser.parse_args()

	results = run_experiments(args.seeds, args.samples, args.structures, args.noises, args.models, args.budget, args.first_seed, args.jobs)
	args.output.parent.mkdir(parents=True, exist_ok=True)
	results.to_csv(args.output, index=False)
	summary = summarize(results)
	summary.to_csv(args.output.with_name(f"{args.output.stem}_summary.csv"), index=False)
	print(summary.round(3).to_string(index=False))
