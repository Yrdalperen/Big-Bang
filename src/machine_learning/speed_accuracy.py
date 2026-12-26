"""
Hız / doğruluk dengesi (B4): RF ağaç sayısı ve SVM destek vektörü sayısı

Soru: Random Forest'ta ağaç sayısını (50 / 100 / 300) düşürürsek doğruluk ne kadar
kaybolur, hız ve model boyutu ne kadar kazanılır? SVM'in yavaşlığı destek vektörü
sayısından mı geliyor?

Ne yapar?
  1) train+val (+ varsa negatifler) için özellikleri BİR KEZ çıkarır.
  2) Her ağaç sayısı için levha-gruplu CV (train_experiment ile aynı bölme) çalıştırır:
     doğruluk, makro-F1, kaçırılan levha, yanlış alarm.
  3) Her ağaç sayısı için tam veriyle eğitip ölçer: eğitim süresi, tahmin süresi
     (aday başına; toplu ve tek tek, n_jobs=1 ile, hat da böyle çalışıyor), model boyutu (MB).
  4) SVM'i tam veriyle eğitip destek vektörü sayısını, tahmin süresini ve boyutunu yazar.
Test parçasına dokunulmaz.

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.machine_learning.speed_accuracy --negatives experiments\\results\\negatives\\detectf_train_g3_all.csv experiments\\results\\negatives\\detectf_val_g3_.csv
"""
import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

from src.feature_extraction.features import FEATURE_NAMES
from src.machine_learning.dataset_index import (RAW_DIR, SPLIT_FILE, build_index,
                                                load_negatives, load_split,
                                                regroup_by_route, select)
from src.machine_learning.random_forest_classifier import RFClassifier
from src.machine_learning.svm_classifier import SVMClassifier
from src.machine_learning.train_experiment import build_xy

RESULTS_DIR = Path("experiments/results")


def ms(seconds):
    return seconds * 1000.0


def size_mb(model):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.joblib"
        joblib.dump(model, p)
        return p.stat().st_size / 1e6


def time_predict(m, Xc, n_single=100):
    """Aday başına tahmin süresi (ms): toplu ve tek tek."""
    m.predict(Xc[:1])  # ısınma
    t0 = time.perf_counter()
    m.predict(Xc)
    batch = ms(time.perf_counter() - t0) / len(Xc)
    n_single = min(n_single, len(Xc))
    t0 = time.perf_counter()
    for i in range(n_single):
        m.predict(Xc[i:i + 1])
    single = ms(time.perf_counter() - t0) / n_single
    return batch, single


def main(argv=None):
    p = argparse.ArgumentParser(description="RF ağaç sayısı / SVM destek vektörü: hız-doğruluk")
    p.add_argument("--features", nargs="+", choices=list(FEATURE_NAMES), default=["hog", "hsv"])
    p.add_argument("--trees", nargs="+", type=int, default=[50, 100, 300])
    p.add_argument("--negatives", nargs="+", default=None)
    p.add_argument("--neg-group", choices=["session", "route"], default="route")
    p.add_argument("--min-side", type=int, default=20)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--candidates", type=int, default=10, help="kare başına aday sayısı (hat: ~10)")
    p.add_argument("--n-test", type=int, default=300, help="süre ölçümünde kullanılacak örnek sayısı")
    p.add_argument("--no-svm", action="store_true", help="SVM destek vektörü ölçümünü atla")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    p.add_argument("--seed", type=int, default=0)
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
    print(f"X boyutu: {X.shape}")

    rng = random.Random(args.seed)
    idx = rng.sample(range(len(X)), min(args.n_test, len(X)))
    Xc = X[idx]

    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    result = {"features": args.features, "n_samples": int(len(y)), "candidates_per_frame": args.candidates,
              "rf": {}, "svm": None}

    print(f"\n{'RF ağaç':>8s}{'doğruluk':>10s}{'makro-F1':>10s}{'kaçırılan':>11s}{'yanlış alarm':>14s}"
          f"{'eğitim s':>10s}{'ms/aday':>9s}{'tek ms':>8s}{'kare ms':>9s}{'boyut MB':>10s}")
    for n in args.trees:
        cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
        oof = np.zeros_like(y)
        for tr, va in cv.split(X, y, groups=g):
            m = RFClassifier(n_estimators=n).fit(X[tr], y[tr])
            oof[va] = m.predict(X[va])
        acc = accuracy_score(y, oof)
        f1 = f1_score(y, oof, average="macro")
        missed = int(((y > 0) & (oof == 0)).sum())
        false_alarm = int(((y == 0) & (oof > 0)).sum())

        t0 = time.perf_counter()
        m = RFClassifier(n_estimators=n).fit(X, y)
        fit_s = time.perf_counter() - t0
        m.model.set_params(n_jobs=1)  # hat da n_jobs=1 kullanıyor
        batch, single = time_predict(m, Xc)
        frame = args.candidates * batch
        mb = size_mb(m.model)
        print(f"{n:8d}{acc:10.3f}{f1:10.3f}{missed:11d}{false_alarm:14d}"
              f"{fit_s:10.1f}{batch:9.3f}{single:8.2f}{frame:9.2f}{mb:10.1f}")
        result["rf"][n] = {"acc": acc, "macro_f1": f1, "missed": missed, "false_alarm": false_alarm,
                           "fit_s": fit_s, "predict_batch_ms": batch, "predict_single_ms": single,
                           "frame_ms": frame, "size_mb": mb}

    if not args.no_svm:
        print("\nSVM (tam veriyle eğitiliyor)...")
        t0 = time.perf_counter()
        m = SVMClassifier().fit(X, y)
        fit_s = time.perf_counter() - t0
        svm = m.model.named_steps["svm"]
        n_sv = int(svm.n_support_.sum())
        batch, single = time_predict(m, Xc)
        frame = args.candidates * batch
        mb = size_mb(m.model)
        print(f"Destek vektörü: {n_sv} / {len(y)} eğitim örneği (%{100 * n_sv / len(y):.1f}), "
              f"sınıf başına {svm.n_support_.tolist()}")
        print(f"Eğitim {fit_s:.1f} s, tahmin {batch:.3f} ms/aday (toplu), {single:.2f} ms/aday (tek), "
              f"kare ({args.candidates} aday) {frame:.2f} ms, model {mb:.1f} MB")
        result["svm"] = {"n_support": n_sv, "n_support_per_class": svm.n_support_.tolist(),
                         "fit_s": fit_s, "predict_batch_ms": batch, "predict_single_ms": single,
                         "frame_ms": frame, "size_mb": mb}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "speed_accuracy.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSonuç yazıldı: {out}")


if __name__ == "__main__":
    main()
