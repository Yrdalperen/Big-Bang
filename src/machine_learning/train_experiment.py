"""
Eğitim / deney scripti (machine_learning modülü)

Ne yapar?
  1) dataset_index'ten seçilen levha kutularını okur, kırpımı 64x64'e getirir.
  2) Özellik çıkarır (şimdilik GEÇİCİ: OpenCV HOG ve/veya HSV histogramı).
     Özellik arkadaşın fonksiyonu gelince sadece `extract_features` değişecek.
  3) Seçilen algoritmayı (svm / rf / knn) levha(key)-gruplu çapraz doğrulama ile
     train+val üzerinde dener. Aynı levha hem eğitimde hem doğrulamada olmaz.
  4) --final verilirse train+val ile eğitip TEST'te SADECE BİR KEZ ölçer.

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.machine_learning.train_experiment --algo svm --features hog
  .venv\\Scripts\\python.exe -m src.machine_learning.train_experiment --algo rf --features hog hsv --weather ClearNoon --blur 0
  .venv\\Scripts\\python.exe -m src.machine_learning.train_experiment --algo svm --features hog --final
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.machine_learning.base_classifier import SINIF_ADLARI
from src.machine_learning.dataset_index import (RAW_DIR, SPLIT_FILE, build_index,
                                                load_crop, load_split, select)

SIZE = (64, 64)
RESULTS_DIR = Path("experiments/results")


# --------------------------------------------------------------------------
# Özellikler (GEÇİCİ: feature-extraction arkadaşının fonksiyonu gelince değişir)
# --------------------------------------------------------------------------
def _hog(bgr64, cell=8, block=2, bins=9):
    """Saf numpy HOG (OpenCV 5'te HOGDescriptor kalktığı için kendimiz yazdık).
    64x64 gri -> 8x8'lik hücreler, 2x2 hücrelik bloklar, 9 yön = 1764 boyut."""
    import cv2
    g = cv2.cvtColor(bgr64, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) * 180.0 / np.pi) % 180.0
    pos = ang / (180.0 / bins)
    b0 = np.floor(pos).astype(int) % bins
    w1 = pos - np.floor(pos)
    b1 = (b0 + 1) % bins
    n = g.shape[0] // cell
    hist = np.zeros((n, n, bins), np.float32)
    for b in range(bins):
        c = mag * (1 - w1) * (b0 == b) + mag * w1 * (b1 == b)
        hist[:, :, b] = c.reshape(n, cell, n, cell).sum(axis=(1, 3))
    out = []
    for i in range(n - block + 1):
        for j in range(n - block + 1):
            v = hist[i:i + block, j:j + block].ravel()
            out.append(v / np.sqrt((v ** 2).sum() + 1e-6))
    return np.concatenate(out)


def _hsv_hist(bgr64, bins=32):
    import cv2
    hsv = cv2.cvtColor(bgr64, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0], None, [bins], [0, 180]).ravel()
    return h / (h.sum() + 1e-9)


def extract_features(bgr_crop, names):
    """Tek kırpımdan seçilen özellik gruplarını art arda ekleyip döner."""
    import cv2
    img = cv2.resize(bgr_crop, SIZE, interpolation=cv2.INTER_AREA)
    parts = []
    for n in names:
        parts.append({"hog": _hog, "hsv": _hsv_hist}[n](img))
    return np.concatenate(parts).astype(np.float32)


def build_xy(rows, names, raw_dir):
    X, y, g = [], [], []
    for i, r in enumerate(rows):
        crop = load_crop(r, raw_dir)
        if crop is None:
            continue
        X.append(extract_features(crop, names))
        y.append(r["cls"])
        g.append(r["key"])
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)} kutu işlendi")
    return np.array(X), np.array(y), np.array(g)


def make_model(algo):
    if algo == "svm":
        from src.machine_learning.svm_classifier import SVMClassifier
        return SVMClassifier()
    if algo == "rf":
        from src.machine_learning.random_forest_classifier import RFClassifier
        return RFClassifier()
    from src.machine_learning.knn_classifier import KNNClassifier
    return KNNClassifier()


def report(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    labels = sorted(set(y_true) | set(y_pred))
    names = [SINIF_ADLARI[c] for c in labels]
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(classification_report(y_true, y_pred, labels=labels, target_names=names, zero_division=0))
    return acc, f1


def main(argv=None):
    p = argparse.ArgumentParser(description="Levha-gruplu CV ile deney")
    p.add_argument("--algo", choices=["svm", "rf", "knn"], default="svm")
    p.add_argument("--features", nargs="+", choices=["hog", "hsv"], default=["hog"])
    p.add_argument("--weather", nargs="+", default=None, help="örn. ClearNoon CloudyNoon")
    p.add_argument("--blur", type=float, default=None, help="0 ya da 0.45")
    p.add_argument("--test-blur", type=float, default=None,
                   help="--final'da test için farklı blur (varsayılan: --blur ile aynı)")
    p.add_argument("--min-side", type=int, default=None, help="çok küçük kutuları ele (piksel)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--final", action="store_true", help="train+val ile eğit, TEST'te bir kez ölç")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    args = p.parse_args(argv)

    rows = build_index(args.raw)
    split = load_split(args.split_file)

    dev_rows = (select(rows, split, "train", args.weather, args.blur, args.min_side)
                + select(rows, split, "val", args.weather, args.blur, args.min_side))
    print(f"Geliştirme (train+val) kutu sayısı: {len(dev_rows)}")
    if not dev_rows:
        raise SystemExit("Seçime uyan kutu yok (filtreleri kontrol et).")

    print("Özellikler çıkarılıyor...")
    X, y, g = build_xy(dev_rows, args.features, args.raw)
    print(f"X boyutu: {X.shape}")

    # --- Levha-gruplu çapraz doğrulama ---
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    y_all, p_all = [], []
    for k, (tr, va) in enumerate(cv.split(X, y, groups=g), 1):
        m = make_model(args.algo).fit(X[tr], y[tr])
        pred = m.predict(X[va])
        y_all.extend(y[va])
        p_all.extend(pred)
        print(f"  kat {k}/{args.folds} bitti")
    print("\n=== Gruplu çapraz doğrulama (train+val) ===")
    acc, f1 = report(np.array(y_all), np.array(p_all))
    print(f"Doğruluk: {acc:.3f}   Makro-F1: {f1:.3f}")
    result = {"algo": args.algo, "features": args.features, "weather": args.weather,
              "blur": args.blur, "cv_acc": acc, "cv_macro_f1": f1}

    # --- Test (sadece --final ile, en son) ---
    if args.final:
        tb = args.blur if args.test_blur is None else args.test_blur
        test_rows = select(rows, split, "test", args.weather, tb, args.min_side)
        Xt, yt, _ = build_xy(test_rows, args.features, args.raw)
        m = make_model(args.algo).fit(X, y)
        print("\n=== TEST ===")
        tacc, tf1 = report(yt, m.predict(Xt))
        print(f"Doğruluk: {tacc:.3f}   Makro-F1: {tf1:.3f}")
        result.update({"test_blur": tb, "test_acc": tacc, "test_macro_f1": tf1})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.algo}_{'-'.join(args.features)}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Sonuç yazıldı: {out}")


if __name__ == "__main__":
    main()
