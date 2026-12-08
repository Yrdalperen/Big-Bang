"""
SVM sınıflandırıcı (machine_learning modülü)

Ölçekleme + SVM tek Pipeline içinde: ölçekleme parametreleri sadece eğitim
verisinden öğrenilir (docs/Feature_Extraction_Methods.md, Bölüm 13.2).
"""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.machine_learning.base_classifier import BaseClassifier


class SVMClassifier(BaseClassifier):
    def __init__(self, C=1.0, gamma="scale", kernel="rbf", random_state=42):
        self.params = dict(C=C, gamma=gamma, kernel=kernel, random_state=random_state)
        super().__init__()

    def _build_model(self):
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                class_weight="balanced",  # az örnekli sınıfa (Dur) daha çok önem
                probability=True,         # güven skoru için
                **self.params,
            )),
        ])
