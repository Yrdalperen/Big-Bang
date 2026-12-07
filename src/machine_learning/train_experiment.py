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
    """(X, y, gruplar, kullanılan_satırlar) döner. Okunamayan kırpımlar atlanır."""
    X, y, g, used = [], [], [], []
    for i, r in enumerate(rows):
        crop = load_crop(r, raw_dir)
        if crop is None:
            continue
        X.append(extract_features(crop, names))
        y.append(r["cls"])
        g.append(r["key"])
        used.append(r)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)} kutu işlendi")
    return np.array(X), np.array(y), np.array(g), used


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


def per_condition(used, y_true, y_pred):
    """Hava/blur koşulu başına ayrı doğruluk ve makro-F1 tablosu."""
    from sklearn.metrics import accuracy_score, f1_score
    keys = sorted({(r["weather"], r["blur"]) for r in used})
    print(f"{'koşul':28s}{'kutu':>7s}{'doğruluk':>10s}{'makro-F1':>10s}")
    out = {}
    for w, b in keys:
        idx = [i for i, r in enumerate(used) if r["weather"] == w and r["blur"] == b]
        yt, yp = y_true[idx], y_pred[idx]
        acc = accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, average="macro")
        print(f"{f'{w} (blur {b:g})':28s}{len(idx):7d}{acc:10.3f}{f1:10.3f}")
        out[f"{w}_b{b:g}"] = {"n": len(idx), "acc": acc, "macro_f1": f1}
    return out


def tag_of(args):
    w = "tum" if not args.weather else "-".join(args.weather)
    b = "hepsi" if args.blur is None else f"b{args.blur:g}"
    t = f"{args.algo}_{'-'.join(args.features)}_{w}_{b}"
    if args.eval_weather or args.eval_blur is not None:
        ew = "tum" if not args.eval_weather else "-".join(args.eval_weather)
        eb = "hepsi" if args.eval_blur is None else f"b{args.eval_blur:g}"
        t += f"_val-{ew}_{eb}"
    return t


def main(argv=None):
    p = argparse.ArgumentParser(description="Levha-gruplu CV / koşullar arası deney")
    p.add_argument("--algo", choices=["svm", "rf", "knn"], default="svm")
    p.add_argument("--features", nargs="+", choices=["hog", "hsv"], default=["hog"])
    p.add_argument("--weather", nargs="+", default=None,
                   help="EĞİTİM hava koşulu/koşulları, örn. ClearNoon CloudyNoon (boş: hepsi)")
    p.add_argument("--blur", type=float, default=None, help="EĞİTİM blur değeri: 0 ya da 0.45 (boş: hepsi)")
    p.add_argument("--eval-weather", nargs="+", default=None,
                   help="Koşullar arası mod: VAL parçasında bu hava koşulunda ölç")
    p.add_argument("--eval-blur", type=float, default=None,
                   help="Koşullar arası mod: VAL parçasında bu blur değerinde ölç")
    p.add_argument("--test-weather", nargs="+", default=None,
                   help="--final'da test için hava (varsayılan: --weather ile aynı)")
    p.add_argument("--test-blur", type=float, default=None,
                   help="--final'da test için blur (varsayılan: --blur ile aynı)")
    p.add_argument("--min-side", type=int, default=None, help="çok küçük kutuları ele (piksel)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--final", action="store_true", help="train+val ile eğit, TEST'te bir kez ölç")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    args = p.parse_args(argv)

    rows = build_index(args.raw)
    split = load_split(args.split_file)
    result = {"algo": args.algo, "features": args.features, "weather": args.weather, "blur": args.blur}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- Koşullar arası mod (TEST'e dokunmaz) ----------------
    if args.eval_weather or args.eval_blur is not None:
        tr_rows = select(rows, split, "train", args.weather, args.blur, args.min_side)
        ev_rows = select(rows, split, "val", args.eval_weather, args.eval_blur, args.min_side)
        print(f"Eğitim (train) kutu: {len(tr_rows)}   Ölçüm (val) kutu: {len(ev_rows)}")
        if not tr_rows or not ev_rows:
            raise SystemExit("Seçime uyan kutu yok (filtreleri kontrol et).")
        print("Özellikler çıkarılıyor...")
        X, y, _, _ = build_xy(tr_rows, args.features, args.raw)
        Xe, ye, _, used = build_xy(ev_rows, args.features, args.raw)
        m = make_model(args.algo).fit(X, y)
        pred = m.predict(Xe)
        print("\n=== Koşullar arası ölçüm (VAL) ===")
        acc, f1 = report(ye, pred)
        print(f"Doğruluk: {acc:.3f}   Makro-F1: {f1:.3f}")
        result.update({"mode": "cross", "eval_weather": args.eval_weather,
                       "eval_blur": args.eval_blur, "val_acc": acc, "val_macro_f1": f1})
        result["by_condition"] = per_condition(used, ye, pred)
        out = RESULTS_DIR / f"{tag_of(args)}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Sonuç yazıldı: {out}")
        return

    # ---------------- Levha-gruplu çapraz doğrulama ----------------
    dev_rows = (select(rows, split, "train", args.weather, args.blur, args.min_side)
                + select(rows, split, "val", args.weather, args.blur, args.min_side))
    print(f"Geliştirme (train+val) kutu sayısı: {len(dev_rows)}")
    if not dev_rows:
        raise SystemExit("Seçime uyan kutu yok (filtreleri kontrol et).")

    print("Özellikler çıkarılıyor...")
    X, y, g, used = build_xy(dev_rows, args.features, args.raw)
    print(f"X boyutu: {X.shape}")

    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros_like(y)  # her kutunun, kendisi eğitimde yokken alınan tahmini
    for k, (tr, va) in enumerate(cv.split(X, y, groups=g), 1):
        m = make_model(args.algo).fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
        print(f"  kat {k}/{args.folds} bitti")
    print("\n=== Gruplu çapraz doğrulama (train+val) ===")
    acc, f1 = report(y, oof)
    print(f"Doğruluk: {acc:.3f}   Makro-F1: {f1:.3f}")
    print("\n--- Koşul bazında ---")
    result.update({"mode": "cv", "cv_acc": acc, "cv_macro_f1": f1,
                   "by_condition": per_condition(used, y, oof)})

    # ---------------- Test (sadece --final ile, en son) ----------------
    if args.final:
        tw = args.weather if args.test_weather is None else args.test_weather
        tb = args.blur if args.test_blur is None else args.test_blur
        test_rows = select(rows, split, "test", tw, tb, args.min_side)
        Xt, yt, _, tused = build_xy(test_rows, args.features, args.raw)
        m = make_model(args.algo).fit(X, y)
        pt = m.predict(Xt)
        print("\n=== TEST ===")
        tacc, tf1 = report(yt, pt)
        print(f"Doğruluk: {tacc:.3f}   Makro-F1: {tf1:.3f}")
        print("\n--- Test, koşul bazında ---")
        result.update({"test_weather": tw, "test_blur": tb, "test_acc": tacc,
                       "test_macro_f1": tf1, "test_by_condition": per_condition(tused, yt, pt)})

    out = RESULTS_DIR / f"{tag_of(args)}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Sonuç yazıldı: {out}")


if __name__ == "__main__":
    main()
