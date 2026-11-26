"""Shared preprocessing + grid-search training (used by every model)."""
import time, joblib
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import CAT, MODELS

def make_pipeline(model, num, step):
    prep = ColumnTransformer([("num", StandardScaler(), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("prep", prep), (step, model)])

def train(m, num, step, X, y, groups, scoring):
    """Grid-search model file `m` (needs NAME, SLUG, MODEL, GRID); save best pipeline."""
    gs = GridSearchCV(make_pipeline(m.MODEL, num, step), m.GRID, cv=GroupKFold(5),
                      scoring=scoring, n_jobs=-1)
    t0 = time.time(); gs.fit(X, y, groups=groups); secs = time.time() - t0
    kind = "classification" if step == "clf" else "regression"
    (MODELS / kind).mkdir(parents=True, exist_ok=True)
    joblib.dump(gs.best_estimator_, MODELS / kind / f"{m.SLUG}.joblib")
    print(f"{m.NAME}: {secs:.1f}s  best={gs.best_params_}")
    return gs, secs
