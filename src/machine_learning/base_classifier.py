"""
Ortak sınıflandırıcı arayüzü (machine_learning modülü)

Neden var?
  SVM, Random Forest ve KNN aynı şekilde çağrılabilsin diye. Deney planında
  7 özellik kombinasyonu x 3 algoritma = 21 deney var. Aynı arayüz sayesinde
  deney kodu algoritmayı değiştirirken tek satır değiştirir.

Alt sınıflar sadece _build_model() yazar; fit/predict/save/load burada hazır.

Girdi sözleşmesi:
  X : (örnek_sayısı, özellik_sayısı) boyutunda sayı dizisi.
      Özellik sayısı sabit kodlanmaz; HOG, HSV, geometrik veya birleşimi
      (ör. 1764 + 32 + 7 = 1803) olabilir.
  y : (örnek_sayısı,) boyutunda sınıf numaraları (0-5)

Sınıflar (docs/Dataset_Classes.md):
  0 Levha değil, 1 Dur, 2 Yol Ver, 3 30, 4 Yaya geçidi, 5 Kasis
"""
from pathlib import Path

import joblib
import numpy as np

SINIF_ADLARI = {
    0: "Levha değil",
    1: "Dur",
    2: "Yol Ver",
    3: "30",
    4: "Yaya geçidi",
    5: "Kasis",
}


class BaseClassifier:
    """Üç algoritmanın ortak arayüzü."""

    def __init__(self):
        self.model = self._build_model()
        self.is_fitted = False

    def _build_model(self):
        """Alt sınıflar scikit-learn modelini burada kurar."""
        raise NotImplementedError

    def fit(self, X, y):
        """Modeli eğitir. Ölçekleme parametreleri de burada, sadece
        eğitim verisinden öğrenilir."""
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X):
        """Her örnek için sınıf numarasını döner.

        predict_with_confidence ile aynı kararı verir. (SVM'de ham predict()
        ile olasılığın argmax'ı nadiren ayrışabilir; çıktıda sınıf ve güven
        tutarlı olsun diye ikisi de olasılığa dayanır.)"""
        return self.predict_with_confidence(X)[0]

    def predict_with_confidence(self, X):
        """(sınıf numaraları, güven skorları) döner. Güven 0-1 arasıdır."""
        self._check_fitted()
        proba = self.model.predict_proba(X)
        indeks = np.argmax(proba, axis=1)
        siniflar = self.model.classes_[indeks]
        guven = proba[np.arange(len(proba)), indeks]
        return siniflar, guven

    def save(self, path):
        """Eğitilmiş modeli dosyaya yazar (ör. experiments/results/svm.joblib)."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path):
        """save() ile yazılmış modeli geri yükler."""
        obj = cls()
        obj.model = joblib.load(path)
        obj.is_fitted = True
        return obj

    def _check_fitted(self):
        if not self.is_fitted:
            raise RuntimeError("Model henüz eğitilmedi, önce fit() çağır.")
