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
