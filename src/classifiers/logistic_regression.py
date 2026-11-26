"""Logistic Regression: linear baseline."""
from sklearn.linear_model import LogisticRegression
from ..config import SEED

NAME, SLUG = "Logistic Regression", "logistic_regression"
MODEL = LogisticRegression(max_iter=2000, random_state=SEED)
GRID = {"clf__C": [0.01, 0.1, 1, 10]}
