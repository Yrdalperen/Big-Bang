"""
Özellik çıkarımının TEK giriş noktası: bir kesitten sınıflandırıcıya gidecek vektör.

Eğitim (train_experiment, train_model) ve gerçek kullanım (integration/pipeline) bu
fonksiyonu çağırır. Böylece eğitimde ve hatta birebir aynı özellik hesaplanır.

Özellik grupları (isimler --features seçenekleriyle aynı):
  hog   1764  şekil ve iç desen (src/feature_extraction/hog.py)
  hsv     32  renk dağılımı     (src/feature_extraction/color.py)
  shape    7  dış hat biçimi    (src/feature_extraction/shape.py)

Vektör, `names` sırasıyla grupların art arda eklenmesidir. Uzunluğu SADECE `names`'e
bağlıdır, kesitin boyutuna bağlı değildir: ("hog",) -> 1764, ("hog", "hsv") -> 1796,
("hog", "hsv", "shape") -> 1803.

Kullanım:
  from src.feature_extraction.features import extract_features, extract_features_batch
  v = extract_features(kesit, ("hog", "hsv"))          # (1796,) float32
  X = extract_features_batch([k1, k2], ("hog", "hsv"))  # (2, 1796)

Hız ölçümü (proje kök klasöründen, data/processed gerekir):
  .venv\\Scripts\\python.exe -m src.feature_extraction.features --limit 1000
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.feature_extraction.color import HSV_LENGTH, extract_hsv
from src.feature_extraction.hog import HOG_LENGTH, extract_hog
from src.feature_extraction.preprocess import read_image
from src.feature_extraction.shape import SHAPE_LENGTH, extract_shape

# isim -> (fonksiyon, sabit uzunluk). Yeni grup eklemek için sadece buraya bir satır.
_GROUPS = {
    "hog": (extract_hog, HOG_LENGTH),
    "hsv": (extract_hsv, HSV_LENGTH),
    "shape": (extract_shape, SHAPE_LENGTH),
}
FEATURE_NAMES = tuple(_GROUPS)                # ("hog", "hsv", "shape")
DEFAULT_NAMES = ("hog", "hsv")


def _check_names(names):
    if isinstance(names, str):                # extract_features(k, "hog") da çalışsın
        names = (names,)
    names = tuple(names)
    if not names:
        raise ValueError("En az bir özellik grubu seçilmeli")
    unknown = [n for n in names if n not in _GROUPS]
    if unknown:
        raise ValueError(f"Bilinmeyen özellik: {unknown}. Seçenekler: {FEATURE_NAMES}")
    return names


def feature_length(names=DEFAULT_NAMES):
    """Seçilen grupların toplam vektör uzunluğu (kesit gerekmeden)."""
    return sum(_GROUPS[n][1] for n in _check_names(names))


def extract_features(crop_bgr, names=DEFAULT_NAMES):
    """
    crop_bgr : herhangi boyutta uint8 BGR (ya da BGRA / gri) kesit. Nereden geldiğini
               bilmez: eğitim verisi, ham kare ya da detect() çıktısı olabilir.
    names    : hangi özellik grupları, hangi SIRAYLA eklenecek.
    Döner    : 1 boyutlu np.float32 vektör, uzunluğu feature_length(names).
    """
    names = _check_names(names)
    parts = [_GROUPS[n][0](crop_bgr) for n in names]
    return np.concatenate(parts).astype(np.float32, copy=False)


def extract_features_batch(crops, names=DEFAULT_NAMES):
    """Kesit listesinden (N, D) matris. Liste boşsa (0, D)."""
    names = _check_names(names)
    if len(crops) == 0:
        return np.empty((0, feature_length(names)), np.float32)
    return np.stack([extract_features(c, names) for c in crops])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Özellik vektörü uzunlukları ve hız ölçümü")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--limit", type=int, default=1000, help="en fazla bu kadar kesit")
    args = parser.parse_args(argv)

    crops = []
    for s in sorted(Path(args.processed).iterdir()):
        if not (s / "crops.json").exists():
            continue
        for r in json.loads((s / "crops.json").read_text(encoding="utf-8")):
            crops.append(read_image(s / "crops" / r["file"]))
            if len(crops) >= args.limit:
                break
        if len(crops) >= args.limit:
            break
    if not crops:
        print(f"{args.processed} içinde kesit yok (bkz. docs/Processed_Data.md)")
        return
    print(f"{len(crops)} kesit")
    for names in [(n,) for n in FEATURE_NAMES] + [FEATURE_NAMES]:
        t = time.perf_counter()
        X = extract_features_batch(crops, names)
        ms = (time.perf_counter() - t) / len(crops) * 1000
        print(f"  {'+'.join(names):10s} -> {X.shape[1]:5d} boyut, {ms:.3f} ms/kesit")


if __name__ == "__main__":
    main()
