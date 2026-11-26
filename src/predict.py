"""Load a saved model and predict (used by app.py)."""
import joblib, pandas as pd
from functools import lru_cache
from .config import MODELS, CAT, NUM_CLS, NUM_REG, TEST_SEASON

@lru_cache(maxsize=None)
def load(kind, slug):
    return joblib.load(MODELS / kind / f"{slug}.joblib")   # only load files you trained yourself

def chase_row(target, score, wickets, overs, bat, bowl, venue, toss_winner, toss_decision):
    rem = 120 - overs * 6
    return dict(target=target, current_score=score, wickets_lost=wickets, overs_completed=overs,
                balls_remaining=rem, current_run_rate=score / overs,
                required_run_rate=(target - score) * 6 / rem, season=TEST_SEASON,
                batting_team=bat, bowling_team=bowl, venue=venue,
                toss_winner=toss_winner, toss_decision=toss_decision)

def chase_probability(slug, **kw):
    return float(load("classification", slug).predict_proba(pd.DataFrame([chase_row(**kw)])[NUM_CLS + CAT])[0, 1])

def replay(slug, snapshots):
    """Win probability after each over of one match (rows of chase.csv)."""
    return load("classification", slug).predict_proba(snapshots[NUM_CLS + CAT])[:, 1]

def predict_total(slug, score, wickets, overs, bat, bowl, venue, toss_winner, toss_decision):
    row = dict(current_score=score, wickets_lost=wickets, overs_completed=overs,
               balls_remaining=120 - overs * 6, current_run_rate=score / overs, season=TEST_SEASON,
               batting_team=bat, bowling_team=bowl, venue=venue,
               toss_winner=toss_winner, toss_decision=toss_decision)
    return max(float(load("regression", slug).predict(pd.DataFrame([row])[NUM_REG + CAT])[0]), score)
