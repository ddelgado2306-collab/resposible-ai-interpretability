import numpy as np
from scipy.special import expit
from sklearn.model_selection import train_test_split

def standardize(v):
	return (v - v.mean()) / v.std()


# Generate dataser based on the structure, samples, features
def generate_dataset(structure="linear", n_samples=5000, n_features=10, label_noise=0.0, logit_std=1.5, interaction_share=0.5, seed=42):
	if n_samples < 2 or n_features < 6 or not 0 <= label_noise <= 0.5 or logit_std <= 0 or not 0 < interaction_share < 1:
		raise ValueError("Require n_samples >= 2, n_features >= 6, 0 <= label_noise <= 0.5, logit_std > 0, and 0 < interaction_share < 1")

	rng = np.random.default_rng(seed)
	X = rng.normal(size=(n_samples, n_features))

	# threshold, quadratic, sine, linear and abs shapes, so not every main effect is symmetric
	additive = np.where(X[:, 0] > 0, 1.0, -1.0) + X[:, 1] ** 2 + np.sin(2 * X[:, 2]) + X[:, 3] - X[:, 4] ** 2 + np.abs(X[:, 5])
	pairwise = X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3] + X[:, 4] * X[:, 5]
	higher_order = X[:, :3].prod(axis=1) + X[:, 3:6].prod(axis=1)

	if structure == "linear":
		signal = X[:, :6].sum(axis=1)
	elif structure == "additive":
		signal = additive
	elif structure in ("pairwise", "higher_order"):
		# interactions give a fixed share of the logit variance on top of the main effects
		# (the products are uncorrelated with the main effects, so the variances just add)
		interactions = pairwise if structure == "pairwise" else higher_order
		signal = np.sqrt(1 - interaction_share) * standardize(additive) + np.sqrt(interaction_share) * standardize(interactions)
	elif structure == "pairwise_pure":
		signal = pairwise
	elif structure == "higher_order_pure":
		signal = higher_order
	else:
		raise ValueError(f"Unknown structure: {structure}")

	logits = standardize(signal) * logit_std
	p = expit(logits)
	y_clean = rng.binomial(1, p)
	y = y_clean ^ (rng.random(n_samples) < label_noise)
	p = label_noise + (1 - 2 * label_noise) * p
	return {"X": X, "y": y, "y_clean": y_clean, "logits": logits, "probabilities": p}

# Create the train/val/eval split
def split_indices(y, val_size=0.2, test_size=0.2, seed=42):
	if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
		raise ValueError("Require val_size > 0, test_size > 0, and val_size + test_size < 1")

	idx = np.arange(len(y))
	train, rest = train_test_split(idx, test_size=val_size + test_size, random_state=seed, stratify=y)
	val, test = train_test_split(rest, test_size=test_size / (val_size + test_size), random_state=seed, stratify=y[rest])
	return {"train": train, "val": val, "test": test}
