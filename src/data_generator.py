import numpy as np
from scipy.special import expit
from sklearn.model_selection import train_test_split

# Generate dataser based on the structure, samples, features
def generate_dataset(structure="linear", n_samples=5000, n_features=10, label_noise=0.0, logit_std=1.5, seed=42):
	if n_samples < 2 or n_features < 6 or not 0 <= label_noise <= 0.5 or logit_std <= 0:
		raise ValueError("Require n_samples >= 2, n_features >= 6, 0 <= label_noise <= 0.5, and logit_std > 0")
	
	rng = np.random.default_rng(seed)
	X = rng.normal(size=(n_samples, n_features))

	if structure == "linear":
		signal = X[:, :6].sum(axis=1)
	elif structure == "additive":
		signal = (X[:, :3] ** 2 - X[:, 3:6] ** 2).sum(axis=1)
	elif structure == "pairwise":
		signal = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5]
	elif structure == "higher_order":
		signal = X[:, :3].prod(axis=1) + X[:, 3:6].prod(axis=1)
	else:
		raise ValueError(f"Unknown structure: {structure}")

	logits = (signal - signal.mean()) / signal.std() * logit_std
	p = expit(logits)
	y = rng.binomial(1, p) ^ (rng.random(n_samples) < label_noise)
	p = label_noise + (1 - 2 * label_noise) * p
	return {"X": X, "y": y, "logits": logits, "probabilities": p}

# Create the train/val/eval split
def split_indices(y, val_size=0.2, test_size=0.2, seed=42):
	if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
		raise ValueError("Require val_size > 0, test_size > 0, and val_size + test_size < 1")

	idx = np.arange(len(y))
	train, rest = train_test_split(idx, test_size=val_size + test_size, random_state=seed, stratify=y)
	val, test = train_test_split(rest, test_size=test_size / (val_size + test_size), random_state=seed, stratify=y[rest])
	return {"train": train, "val": val, "test": test}
