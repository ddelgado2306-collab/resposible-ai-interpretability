import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


MODELS = ("logistic", "tree", "ebm", "ebm_pairwise", "xgboost")


# Random-search spaces. The interpretability limits (tree depth <= 4, 10 pairwise terms) are fixed, not tuned past.
def sample_params(name, rng):
	if name == "logistic":
		return {"C": 10 ** rng.uniform(-3, 2)}
	if name == "tree":
		return {"max_depth": int(rng.integers(2, 5)), "min_samples_leaf": int(rng.integers(5, 201)), "criterion": str(rng.choice(["gini", "entropy"]))}
	if name in ("ebm", "ebm_pairwise"):
		return {"learning_rate": 10 ** rng.uniform(-2, -1), "max_bins": int(rng.choice([32, 64, 256])), "min_samples_leaf": int(rng.integers(2, 51))}
	if name == "xgboost":
		return {
			"max_depth": int(rng.integers(2, 9)), "n_estimators": int(rng.choice([100, 200, 400, 800])),
			"learning_rate": 10 ** rng.uniform(-2, np.log10(0.3)), "subsample": rng.uniform(0.6, 1),
			"colsample_bytree": rng.uniform(0.6, 1), "min_child_weight": int(rng.integers(1, 11))
		}
	raise ValueError(f"Unknown model: {name}")


def make_model(name, seed=42, **params):
	if name == "logistic":
		return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed, **params))
	if name == "tree":
		params = {"max_depth": 4, "min_samples_leaf": 25, **params}
		return DecisionTreeClassifier(random_state=seed, **params)
	if name in ("ebm", "ebm_pairwise"):
		from interpret.glassbox import ExplainableBoostingClassifier
		return ExplainableBoostingClassifier(interactions=0 if name == "ebm" else 10, outer_bags=4, n_jobs=1, random_state=seed, **params)
	if name == "xgboost":
		params = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, **params}
		return XGBClassifier(tree_method="hist", n_jobs=2, random_state=seed, eval_metric="logloss", **params)
	raise ValueError(f"Unknown model: {name}")
