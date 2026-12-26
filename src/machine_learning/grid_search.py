"""
Hiperparametre taraması (B1: grid search)

Soru: Algoritmaların ayarları (SVM: C ve gamma, RF: derinlik ve özellik sayısı,
KNN: komşu sayısı ve ağırlık) varsayılanlardan daha iyi olabilir mi?

Nasıl çalışır?
  1) Özellikler BİR KEZ çıkarılır (train+val, sınıf 0 dahil).
  2) Her ayar kombinasyonu için levha-gruplu çapraz doğrulama (train_experiment ile
     aynı bölme: StratifiedGroupKFold, random_state=42) çalıştırılır.
  3) Her kombinasyon için doğruluk, makro-F1, kaçırılan levha ve yanlış alarm yazılır.
     En iyi kombinasyon makro-F1'e göre işaretlenir (eşitlikte yanlış alarm az olan).
Test parçasına dokunulmaz.

Hız için SVM taramasında olasılık (probability) KAPALIDIR: ayar sıralaması aynı kalır,
ama 5-6 kat hızlıdır. Seçilen ayarla son modeli SVMClassifier(C=..., gamma=...) ile kurarsın.

SVM gamma değerleri "scale" katları olarak verilir: scale = 1 / özellik_sayısı
(StandardScaler'dan sonra her özelliğin varyansı 1'dir).

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.machine_learning.grid_search --negatives experiments\\results\\negatives\\detectf_train_g3_all.csv experiments\\results\\negatives\\detectf_val_g3_.csv
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from src.feature_extraction.features import FEATURE_NAMES
from src.machine_learning.dataset_index import (RAW_DIR, SPLIT_FILE, build_index,
                                                load_negatives, load_split,
                                                regroup_by_route, select)
from src.machine_learning.knn_classifier import KNNClassifier
from src.machine_learning.random_forest_classifier import RFClassifier
from src.machine_learning.train_experiment import build_xy

RESULTS_DIR = Path("experiments/results")


def make_svm(X_dim, C, gamma_mult):
    """Hızlı SVM (olasılıksız); gamma = (1/özellik_sayısı) x gamma_mult."""
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=C, gamma=gamma_mult / X_dim, kernel="rbf", class_weight="balanced")),
    ])


def make_rf(max_depth, max_features, n_estimators):
    m = RFClassifier(n_estimators=n_estimators)
    m.model.set_params(max_depth=max_depth, max_features=max_features, n_jobs=-1)
    return m.model


def make_knn(k, weights):
    return KNNClassifier(n_neighbors=k, weights=weights).model


def cross_val(make, X, y, g, folds):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    oof = np.zeros_like(y)
    for tr, va in cv.split(X, y, groups=g):
        oof[va] = make().fit(X[tr], y[tr]).predict(X[va])
    return {"acc": accuracy_score(y, oof),
            "macro_f1": f1_score(y, oof, average="macro"),
            "missed": int(((y > 0) & (oof == 0)).sum()),
            "false_alarm": int(((y == 0) & (oof > 0)).sum())}


def run_grid(name, combos, make_for, X, y, g, folds, result):
    print(f"\n=== {name}: {len(combos)} kombinasyon ===")
    print(f"{'ayar':34s}{'doğruluk':>10s}{'makro-F1':>10s}{'kaçırılan':>11s}{'yanlış alarm':>14s}{'süre s':>9s}")
    rows = []
    for combo in combos:
        t0 = time.perf_counter()
        r = cross_val(lambda: make_for(*combo), X, y, g, folds)
        r["seconds"] = time.perf_counter() - t0
        r["params"] = list(combo)
        rows.append(r)
        print(f"{str(combo):34s}{r['acc']:10.3f}{r['macro_f1']:10.3f}{r['missed']:11d}"
              f"{r['false_alarm']:14d}{r['seconds']:9.1f}", flush=True)
    best = max(rows, key=lambda r: (round(r["macro_f1"], 4), -r["false_alarm"]))
    print(f"En iyi ({name}, makro-F1'e göre): {tuple(best['params'])}  "
          f"doğruluk {best['acc']:.3f}  makro-F1 {best['macro_f1']:.3f}  "
          f"kaçırılan {best['missed']}  yanlış alarm {best['false_alarm']}")
    result[name] = {"rows": rows, "best": best["params"]}


def main(argv=None):
    p = argparse.ArgumentParser(description="Hiperparametre taraması (levha-gruplu CV)")
    p.add_argument("--algos", nargs="+", choices=["svm", "rf", "knn"], default=["knn", "rf", "svm"])
    p.add_argument("--features", nargs="+", choices=list(FEATURE_NAMES), default=["hog", "hsv"])
    p.add_argument("--negatives", nargs="+", default=None)
    p.add_argument("--neg-group", choices=["session", "route"], default="route")
    p.add_argument("--min-side", type=int, default=20)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--svm-c", nargs="+", type=float, default=[0.5, 1.0, 4.0, 16.0])
    p.add_argument("--svm-gamma", nargs="+", type=float, default=[0.5, 1.0, 2.0],
                   help="gamma = (1/özellik_sayısı) x bu çarpan")
    p.add_argument("--rf-depth", nargs="+", default=["none", "30"],
                   help="RF max_depth (none ya da sayı)")
    p.add_argument("--rf-features", nargs="+", default=["sqrt", "0.05", "0.2"],
                   help="RF max_features (sqrt ya da oran)")
    p.add_argument("--rf-trees", type=int, default=100)
    p.add_argument("--knn-k", nargs="+", type=int, default=[3, 5, 9, 15])
    p.add_argument("--knn-weights", nargs="+", default=["uniform", "distance"])
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    args = p.parse_args(argv)

    rows = build_index(args.raw)
    split = load_split(args.split_file)
    dev = (select(rows, split, "train", None, None, args.min_side)
           + select(rows, split, "val", None, None, args.min_side))
    if args.negatives:
        neg = load_negatives(args.negatives, ["train", "val"], None, None, args.min_side)
        if args.neg_group == "route":
            regroup_by_route(neg, args.raw)
        dev += neg
        print(f"Sınıf 0: {len(neg)} örnek ({args.neg_group} gruplu)")
    print(f"Geliştirme kutusu: {len(dev)}")
    print("Özellikler çıkarılıyor (bir kez)...")
    X, y, g, _ = build_xy(dev, args.features, args.raw)
    print(f"X boyutu: {X.shape}   {args.folds} katlı levha-gruplu CV")

    result = {"features": args.features, "folds": args.folds, "n_samples": int(len(y))}
    d = X.shape[1]

    for algo in args.algos:
        if algo == "knn":
            combos = list(itertools.product(args.knn_k, args.knn_weights))
            run_grid("knn (k, ağırlık)", combos, make_knn, X, y, g, args.folds, result)
        elif algo == "rf":
            depths = [None if s.lower() == "none" else int(s) for s in args.rf_depth]
            feats = [s if s == "sqrt" else float(s) for s in args.rf_features]
            combos = list(itertools.product(depths, feats))
            run_grid(f"rf ({args.rf_trees} ağaç; derinlik, özellik)", combos,
                     lambda dep, ft: make_rf(dep, ft, args.rf_trees), X, y, g, args.folds, result)
        else:
            combos = list(itertools.product(args.svm_c, args.svm_gamma))
            run_grid("svm (C, gamma x scale)", combos,
                     lambda c, gm: make_svm(d, c, gm), X, y, g, args.folds, result)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "grid_search.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nSonuç yazıldı: {out}")


if __name__ == "__main__":
    main()
