import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.data_generator import generate_dataset, split_indices

# tests created with Chat GPT

@pytest.mark.parametrize("structure", ["linear", "additive", "pairwise", "higher_order", "pairwise_pure", "higher_order_pure"])
def test_dataset_properties(structure):
	data = generate_dataset(structure=structure)
	assert data["X"].shape == (5000, 10)
	assert set(np.unique(data["y"])) == {0, 1}
	assert 0.45 < data["y"].mean() < 0.55
	assert np.isclose(data["logits"].std(), 1.5)
	assert 0.7 < roc_auc_score(data["y"], data["probabilities"]) < 1


def test_interaction_share():
	data = generate_dataset(structure="pairwise", n_samples=20000, interaction_share=0.3)
	X = data["X"]
	interactions = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5]
	assert abs(np.corrcoef(data["logits"], interactions)[0, 1] ** 2 - 0.3) < 0.02


def test_reproducibility():
	a = generate_dataset(seed=42)
	b = generate_dataset(seed=42)
	c = generate_dataset(seed=43)
	assert all(np.array_equal(a[key], b[key]) for key in a)
	assert not np.array_equal(a["X"], c["X"])


def test_label_noise():
	clean = generate_dataset(n_samples=10000, label_noise=0)
	noisy = generate_dataset(n_samples=10000, label_noise=0.2)
	assert 0.18 < np.mean(clean["y"] != noisy["y"]) < 0.22
	assert np.array_equal(noisy["y_clean"], clean["y"])
	assert np.allclose(noisy["probabilities"], 0.2 + 0.6 * expit(noisy["logits"]))


def test_seeded_splits():
	y = generate_dataset()["y"]
	a = split_indices(y)
	b = split_indices(y)
	assert all(np.array_equal(a[key], b[key]) for key in a)
	assert [len(a[key]) for key in ("train", "val", "test")] == [3000, 1000, 1000]
	assert np.array_equal(np.sort(np.concatenate(list(a.values()))), np.arange(len(y)))
	assert all(abs(y[idx].mean() - y.mean()) < 0.02 for idx in a.values())
