import pandas as pd

from experiments.select_model import select


def make_runs(val_aucs):
	return pd.DataFrame({"model": list(val_aucs), "val_auc": list(val_aucs.values())}).set_index("model")


def test_picks_simplest_model_within_tolerance():
	runs = make_runs({"logistic": 0.70, "tree": 0.72, "ebm": 0.79, "ebm_pairwise": 0.80, "xgboost": 0.80})
	assert select(runs, tolerance=0.02) == "ebm"


def test_falls_back_to_xgboost():
	runs = make_runs({"logistic": 0.60, "tree": 0.65, "ebm": 0.70, "ebm_pairwise": 0.70, "xgboost": 0.80})
	assert select(runs, tolerance=0.02) == "xgboost"


def test_test_tolerance_excludes_xgboost_fallback():
	from experiments.select_model import evaluate_selection, summarize_selection

	aucs = [
		(0, {"logistic": (0.79, 0.78), "tree": (0.70, 0.70), "ebm": (0.72, 0.72), "ebm_pairwise": (0.73, 0.73), "xgboost": (0.80, 0.80)}),
		(1, {"logistic": (0.79, 0.74), "tree": (0.70, 0.70), "ebm": (0.72, 0.72), "ebm_pairwise": (0.73, 0.73), "xgboost": (0.80, 0.80)}),
		(2, {"logistic": (0.60, 0.61), "tree": (0.63, 0.65), "ebm": (0.66, 0.67), "ebm_pairwise": (0.70, 0.71), "xgboost": (0.80, 0.80)})
	]
	results = pd.DataFrame([
		{"seed": seed, "structure": "linear", "label_noise": 0.0, "model": name,
		 "val_auc": val, "test_auc": test, "test_auc_clean": test, "n_terms": 1, "interaction_order": 1}
		for seed, auc in aucs for name, (val, test) in auc.items()
	])
	selection = evaluate_selection(results, 0.02)
	assert list(selection["selected"]) == ["logistic", "logistic", "xgboost"]
	assert list(selection["test_within_tolerance"].iloc[:2]) == [1.0, 0.0]
	assert pd.isna(selection["test_within_tolerance"].iloc[2])
	summary = summarize_selection(selection).iloc[0]
	assert summary["interpretable_n"] == 2
	assert summary["interpretable_share"] == 2 / 3
	assert summary["test_pass_n"] == 1
	assert summary["test_pass_rate"] == 0.5
	assert "n_terms" not in summary.index


def test_no_interpretable_selection_has_undefined_test_rate():
	from experiments.select_model import evaluate_selection, summarize_selection

	results = pd.DataFrame([
		{"seed": 0, "structure": "linear", "label_noise": 0.0, "model": name,
		 "val_auc": val, "test_auc": val, "test_auc_clean": val, "n_terms": 1, "interaction_order": 1}
		for name, val in {"logistic": 0.60, "tree": 0.61, "ebm": 0.65, "ebm_pairwise": 0.67, "xgboost": 0.80}.items()
	])
	selection = evaluate_selection(results, 0.02)
	assert selection.iloc[0]["selected"] == "xgboost"
	assert pd.isna(summarize_selection(selection).iloc[0]["test_pass_rate"])
