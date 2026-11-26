"""Random Forest regressor."""
from sklearn.ensemble import RandomForestRegressor
from ..config import SEED

NAME, SLUG = "Random Forest", "random_forest"
MODEL = RandomForestRegressor(random_state=SEED, n_jobs=-1)
GRID = {"reg__n_estimators": [100, 300], "reg__max_depth": [5, 8, 12]}
