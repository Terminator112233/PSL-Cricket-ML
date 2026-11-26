"""Random Forest classifier."""
from sklearn.ensemble import RandomForestClassifier
from ..config import SEED

NAME, SLUG = "Random Forest", "random_forest"
MODEL = RandomForestClassifier(random_state=SEED, n_jobs=-1)
GRID = {"clf__n_estimators": [100, 300], "clf__max_depth": [5, 8, 12]}
