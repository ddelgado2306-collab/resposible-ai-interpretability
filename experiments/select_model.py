import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


# Assumed transparency order, not a measured or universal interpretability ranking.
LADDER = ("logistic", "tree", "ebm", "ebm_pairwise")


def select(runs, tolerance=0.02):
	target = runs.loc["xgboost", "val_auc"] - tolerance
	return next((name for name in LADDER if runs.loc[name, "val_auc"] >= target), "xgboost")


def evaluate_selection(results, tolerance=0.02):
	rows = []
	for (seed, structure, noise), runs in results.groupby(["seed", "structure", "label_noise"]):
		runs = runs.set_index("model")
		choice = select(runs, tolerance)
		picked, xgb = runs.loc[choice], runs.loc["xgboost"]
		interpretable = choice != "xgboost"
		cost = xgb["test_auc"] - picked["test_auc"]
		cost_clean = xgb["test_auc_clean"] - picked["test_auc_clean"]
		rows.append({
			"seed": seed, "structure": structure, "label_noise": noise, "tolerance": tolerance, "selected": choice,
			"selected_interpretable": interpretable,
			"test_auc": picked["test_auc"], "cost": cost, "cost_clean": cost_clean,
			"test_within_tolerance": float(cost <= tolerance + 1e-12) if interpretable else np.nan,
			"test_within_tolerance_clean": float(cost_clean <= tolerance + 1e-12) if interpretable else np.nan,
			"n_terms": picked["n_terms"], "interaction_order": picked["interaction_order"]
		})
	return pd.DataFrame(rows)


def summarize_selection(selection):
	summary = selection.groupby(["structure", "label_noise"]).agg(
		picks=("selected", lambda s: ", ".join(f"{name} {count}" for name, count in s.value_counts().items())),
		cost_mean=("cost", "mean"), cost_std=("cost", "std"),
		cost_clean_mean=("cost_clean", "mean"), cost_clean_std=("cost_clean", "std"),
		interpretable_n=("selected_interpretable", "sum"), interpretable_share=("selected_interpretable", "mean"),
		test_pass_n=("test_within_tolerance", "sum"), test_pass_rate=("test_within_tolerance", "mean"),
		test_pass_rate_clean=("test_within_tolerance_clean", "mean"), n=("cost", "size")
	)
	margin = t.ppf(0.975, summary["n"] - 1) / np.sqrt(summary["n"])
	summary["cost_ci95"] = summary["cost_std"] * margin
	summary["cost_clean_ci95"] = summary["cost_clean_std"] * margin
	return summary.drop(columns=["cost_std", "cost_clean_std"]).reset_index()


def tolerance_sweep(results, tolerances=(0.0, 0.005, 0.01, 0.02, 0.03, 0.05)):
	rows = []
	for tolerance in tolerances:
		selection = evaluate_selection(results, tolerance)
		per_scenario = selection.groupby(["structure", "label_noise"])["cost_clean"].mean()
		rows.append({
			"tolerance": tolerance,
			"interpretable_share": selection["selected_interpretable"].mean(),
			"test_pass_rate": selection["test_within_tolerance"].mean(),
			"test_pass_rate_clean": selection["test_within_tolerance_clean"].mean(),
			"mean_cost_clean": selection["cost_clean"].mean(),
			"worst_scenario_cost_clean": per_scenario.max()
		})
	return pd.DataFrame(rows)


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--results", type=Path, default=Path("results/experiments.csv"))
	parser.add_argument("--tolerance", type=float, default=0.02)
	args = parser.parse_args()

	results = pd.read_csv(args.results)
	selection = evaluate_selection(results, args.tolerance)
	selection.to_csv(args.results.with_name(f"{args.results.stem}_selection.csv"), index=False)
	print(summarize_selection(selection).round(3).to_string(index=False))
	print()
	print(tolerance_sweep(results).round(3).to_string(index=False))
