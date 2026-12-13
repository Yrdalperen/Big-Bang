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
from src.feature_extraction.hog import HOG_LENGTH, extract_hog, extract_hog_batch
from src.feature_extraction.preprocess import read_image
from src.feature_extraction.shape import SHAPE_LENGTH, extract_shape



def _one_by_one(fn):
    """Toplu sürümü olmayan (zaten hızlı) gruplar için: kesit kesit hesaplayıp yığar."""
    return lambda crops: np.stack([fn(c) for c in crops])


# isim -> (tek kesit fonksiyonu, toplu fonksiyon, sabit uzunluk).
# Yeni grup eklemek için sadece buraya bir satır. Uzunluğu/içeriği farklı bir sürüm
# (ör. 32x32 HOG) eskisinin YERİNE değil, YENİ bir isimle eklenir (ör. "hog32"):
# aynı isimle içerik değişirse eğitilmiş modeller hata vermeden yanlış çalışır.
_GROUPS = {
    "hog": (extract_hog, extract_hog_batch, HOG_LENGTH),
    "hsv": (extract_hsv, _one_by_one(extract_hsv), HSV_LENGTH),
    "shape": (extract_shape, _one_by_one(extract_shape), SHAPE_LENGTH),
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
    return sum(_GROUPS[n][2] for n in _check_names(names))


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
    """
    Kesit listesinden (N, D) matris; satır i == extract_features(crops[i], names).
    Liste boşsa (0, D). Bir karedeki tüm adaylar için bunu kullanın: HOG bütün
    kesitler için TEK SEFERDE hesaplanır (kesit kesit çağırmaktan ~3 kat hızlı).
    """
    names = _check_names(names)
    if len(crops) == 0:
        return np.empty((0, feature_length(names)), np.float32)
    parts = [_GROUPS[n][1](crops) for n in names]
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Özellik vektörü uzunlukları ve hız ölçümü")
    parser.add_argument("--processed", default="data/processed")
    parser.add_argument("--limit", type=int, default=1000, help="en fazla bu kadar kesit")
    parser.add_argument("--group", type=int, default=30,
                        help="toplu ölçümde grup boyu (bir karedeki aday sayısı)")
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
    n, k = len(crops), args.group

    def ms_per_crop(fn):
        fn(crops[:k])                                  # ısınma (ilk çağrı ölçülmez)
        t = time.perf_counter()
        fn(crops)
        return (time.perf_counter() - t) / n * 1000

    print(f"{n} kesit, ms/kesit. tekli: extract_features kesit kesit; "
          f"toplu-{k}: {k}'lik gruplar (bir karedeki aday sayısı gibi); toplu-hepsi: tek çağrı")
    print(f"  {'özellik':16s} {'boyut':>5s} {'tekli':>7s} {'toplu-' + str(k):>9s} {'toplu-hepsi':>11s}")
    for names in [(m,) for m in FEATURE_NAMES] + [DEFAULT_NAMES, FEATURE_NAMES]:
        single = ms_per_crop(lambda cs: [extract_features(c, names) for c in cs])
        grouped = ms_per_crop(lambda cs: [extract_features_batch(cs[i:i + k], names)
                                          for i in range(0, len(cs), k)])
        whole = ms_per_crop(lambda cs: extract_features_batch(cs, names))
        print(f"  {'+'.join(names):16s} {feature_length(names):5d} {single:7.3f} "
              f"{grouped:9.3f} {whole:11.3f}")


if __name__ == "__main__":
    main()
