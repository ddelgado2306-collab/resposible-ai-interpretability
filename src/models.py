from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


MODELS = ("logistic", "tree", "ebm", "ebm_pairwise", "xgboost")


def make_model(name, seed=42):
	if name == "logistic":
		return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
	if name == "tree":
		return DecisionTreeClassifier(max_depth=4, min_samples_leaf=25, random_state=seed)
	if name in ("ebm", "ebm_pairwise"):
		from interpret.glassbox import ExplainableBoostingClassifier
		return ExplainableBoostingClassifier(interactions=0 if name == "ebm" else 3, outer_bags=2, max_rounds=400, n_jobs=1, random_state=seed)
	if name == "xgboost":
		return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, tree_method="hist", n_jobs=2, random_state=seed, eval_metric="logloss")
	raise ValueError(f"Unknown model: {name}")
