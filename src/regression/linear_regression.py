"""Linear Regression: first-innings total."""
from sklearn.linear_model import LinearRegression

NAME, SLUG = "Linear Regression", "linear_regression"
MODEL = LinearRegression()
GRID = {"reg__fit_intercept": [True]}
