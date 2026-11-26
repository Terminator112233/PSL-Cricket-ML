"""K-Nearest Neighbours."""
from sklearn.neighbors import KNeighborsClassifier

NAME, SLUG = "KNN", "knn"
MODEL = KNeighborsClassifier()
GRID = {"clf__n_neighbors": [5, 15, 31, 51]}
