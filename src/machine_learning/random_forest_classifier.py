"""
Random Forest sınıflandırıcı (machine_learning modülü)

Ağaç tabanlı olduğu için özellik ölçeklemeye ihtiyaç duymaz.
"""
from sklearn.ensemble import RandomForestClassifier

from src.machine_learning.base_classifier import BaseClassifier


class RFClassifier(BaseClassifier):
    def __init__(self, n_estimators=300, max_depth=None, random_state=42):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           random_state=random_state)
        super().__init__()

    def _build_model(self):
        return RandomForestClassifier(
            class_weight="balanced",  # sınıf dengesizliği için
            n_jobs=-1,
            **self.params,
        )
