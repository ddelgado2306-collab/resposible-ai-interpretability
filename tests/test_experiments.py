import numpy as np

from experiments import run_experiments
from src.data_generator import generate_dataset, split_indices


def test_noise_levels_use_identical_splits(monkeypatch):
	def inspect(name, data, splits, seed, budget):
		return {key: tuple(splits[key]) for key in ("train", "val", "test")}

	monkeypatch.setattr(run_experiments, "evaluate_model", inspect)
	clean = run_experiments.run_scenario(42, "pairwise", 0.0, 1000, ("logistic",), 0)[0]
	noisy = run_experiments.run_scenario(42, "pairwise", 0.2, 1000, ("logistic",), 0)[0]
	assert all(clean[key] == noisy[key] for key in ("train", "val", "test"))


def test_splits_follow_clean_labels():
	data = generate_dataset(structure="pairwise", n_samples=1000, label_noise=0.2, seed=42)
	clean = split_indices(data["y_clean"], seed=42)
	noisy = split_indices(data["y"], seed=42)
	assert any(not np.array_equal(clean[key], noisy[key]) for key in clean)
