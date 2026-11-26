"""Decision Tree classifier."""
from sklearn.tree import DecisionTreeClassifier
from ..config import SEED

NAME, SLUG = "Decision Tree", "decision_tree"
MODEL = DecisionTreeClassifier(random_state=SEED)
GRID = {"clf__max_depth": [3, 5, 8, 12], "clf__min_samples_leaf": [5, 20, 50]}
