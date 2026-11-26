"""Gradient Boosting classifier."""
from sklearn.ensemble import GradientBoostingClassifier
from ..config import SEED

NAME, SLUG = "Gradient Boosting", "gradient_boosting"
MODEL = GradientBoostingClassifier(random_state=SEED)
GRID = {"clf__learning_rate": [0.05, 0.1], "clf__n_estimators": [100, 200], "clf__max_depth": [2, 3]}
