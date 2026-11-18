from time import perf_counter

from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from src.models import make_model


def evaluate_model(name, data, splits, seed=42):
	X, y = data["X"], data["y"]
	train, val, test = (splits[key] for key in ("train", "val", "test"))
	model = make_model(name, seed)

	start = perf_counter()
	model.fit(X[train], y[train])
	fit_seconds = perf_counter() - start

	val_prob = model.predict_proba(X[val])[:, 1]
	test_prob = model.predict_proba(X[test])[:, 1]
	oracle_auc = roc_auc_score(y[test], data["probabilities"][test])
	test_auc = roc_auc_score(y[test], test_prob)

	return {
		"model": name,
		"val_auc": roc_auc_score(y[val], val_prob),
		"test_auc": test_auc,
		"balanced_accuracy": balanced_accuracy_score(y[test], test_prob >= 0.5),
		"oracle_auc": oracle_auc,
		"oracle_gap": oracle_auc - test_auc,
		"fit_seconds": fit_seconds
	}
