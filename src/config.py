"""Paths, feature lists and settings shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, RESULTS = ROOT / "data", ROOT / "models", ROOT / "results"
FIGURES = RESULTS / "figures"

SEED, TEST_SEASON = 42, 12
SHOW_PLOTS = False          # True = also open each graph in a window

CAT = ["batting_team", "bowling_team", "venue", "toss_winner", "toss_decision"]
NUM_CLS = ["target", "current_score", "wickets_lost", "overs_completed",
           "balls_remaining", "current_run_rate", "required_run_rate", "season"]
NUM_REG = ["current_score", "wickets_lost", "overs_completed",
           "balls_remaining", "current_run_rate", "season"]
