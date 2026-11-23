import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_generator import generate_dataset, split_indices


STRUCTURES = ("linear", "additive", "pairwise", "higher_order")
# the original interaction-only tasks, kept as an optional stress test
STRESS_STRUCTURES = ("pairwise_pure", "higher_order_pure")


def validate_dataset(structure, label_noise=0.0, seed=42, n_samples=5000, logit_std=1.5):
	data = generate_dataset(structure=structure, label_noise=label_noise, seed=seed, n_samples=n_samples, logit_std=logit_std)
	y = data["y"]
	splits = split_indices(data["y_clean"], seed=seed)

	results = {
		"structure": structure,
		"label_noise": label_noise,
		"seed": seed,
		"prevalence": y.mean(),
		"logit_variance": data["logits"].var(),
		"oracle_auc": roc_auc_score(y, data["probabilities"]),
		**{f"{name}_prevalence": y[idx].mean() for name, idx in splits.items()}
	}

	if not np.isclose(results["logit_variance"], logit_std ** 2):
		raise ValueError(f"Unexpected logit variance for {structure}, seed {seed}")

	return results


def validate_all(seeds=range(10), label_noises=(0.0, 0.1, 0.2), n_samples=10000):
	return pd.DataFrame([
		validate_dataset(structure, noise, seed, n_samples)
		for structure in STRUCTURES for noise in label_noises for seed in seeds
	])


if __name__ == "__main__":
	results = validate_all()
	summary = results.groupby(["structure", "label_noise"])[["prevalence", "logit_variance", "oracle_auc"]].agg(["mean", "std"])
	print(summary.round(3).to_string())
