"""
KNN sınıflandırıcı (machine_learning modülü)

Mesafeye dayalı olduğu için ölçekleme şart: yoksa değeri büyük özellikler
mesafeyi ezer.
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.machine_learning.base_classifier import BaseClassifier


class KNNClassifier(BaseClassifier):
    def __init__(self, n_neighbors=5, weights="distance"):
        self.params = dict(n_neighbors=n_neighbors, weights=weights)
        super().__init__()

    def _build_model(self):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(**self.params)),
        ])
