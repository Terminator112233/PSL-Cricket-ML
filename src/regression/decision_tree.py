"""Decision Tree regressor."""
from sklearn.tree import DecisionTreeRegressor
from ..config import SEED

NAME, SLUG = "Decision Tree", "decision_tree"
MODEL = DecisionTreeRegressor(random_state=SEED)
GRID = {"reg__max_depth": [3, 5, 8, 12], "reg__min_samples_leaf": [5, 20, 50]}
