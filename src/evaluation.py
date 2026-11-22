import json
from time import perf_counter

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.models import make_model, sample_params


# Structural interpretability, reported next to performance:
# n_terms = nonzero coefficients (LR), leaves (tree), shape functions (EBM), total leaves over all trees (XGBoost)
# interaction_order = highest number of features one term/path can combine (tree and XGBoost: depth)
def structure_stats(name, model):
	if name == "logistic":
		return {"n_terms": int(np.count_nonzero(model[-1].coef_)), "interaction_order": 1}
	if name == "tree":
		return {"n_terms": int(model.get_n_leaves()), "interaction_order": int(model.get_depth())}
	if name in ("ebm", "ebm_pairwise"):
		return {"n_terms": len(model.term_features_), "interaction_order": max(len(term) for term in model.term_features_)}
	trees = model.get_booster().get_dump()
	return {"n_terms": sum(tree.count("leaf=") for tree in trees), "interaction_order": int(model.get_params()["max_depth"])}


def evaluate_model(name, data, splits, seed=42, budget=30):
	X, y, y_clean = data["X"], data["y"], data["y_clean"]
	train, val, test = (splits[key] for key in ("train", "val", "test"))

	# random search, same budget for every model, picked on validation AUC (budget=0 just uses the defaults)
	rng = np.random.default_rng(seed + 1000)  # separate stream from the data generator
	configs = [sample_params(name, rng) for _ in range(budget)] or [{}]
	val_auc, model, params = -1, None, None

	start = perf_counter()
	for candidate in configs:
		fitted = make_model(name, seed, **candidate).fit(X[train], y[train])
		auc = roc_auc_score(y[val], fitted.predict_proba(X[val])[:, 1])
		if auc > val_auc:
			val_auc, model, params = auc, fitted, candidate
	fit_seconds = perf_counter() - start

	test_prob = model.predict_proba(X[test])[:, 1]
	oracle_auc = roc_auc_score(y[test], data["probabilities"][test])
	test_auc = roc_auc_score(y[test], test_prob)

	return {
		"model": name,
		"val_auc": val_auc,
		"test_auc": test_auc,
		"balanced_accuracy": balanced_accuracy_score(y[test], test_prob >= 0.5),
		"oracle_auc": oracle_auc,
		"oracle_gap": oracle_auc - test_auc,
		# label flips shrink every AUC gap by (1 - 2 * noise) on their own, so for H3 we also
		# score against the labels before flipping (the models themselves only ever see noisy ones)
		"test_auc_clean": roc_auc_score(y_clean[test], test_prob),
		"oracle_auc_clean": roc_auc_score(y_clean[test], data["probabilities"][test]),
		"fit_seconds": fit_seconds,  # whole search, not one fit
		"params": json.dumps(params),
		**structure_stats(name, model)
	}
