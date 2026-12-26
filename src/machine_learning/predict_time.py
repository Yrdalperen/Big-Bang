"""
Tahmin süresi ölçümü (B1'in hız kısmı)

Soru: Bir levha adayını sınıflandırmak kaç milisaniye sürüyor? Algoritmalar kare başına
~300 aday ile ≤50 ms hedefine sığıyor mu?

Ne yapar?
  1) train (+ varsa negatifler) ile her algoritmayı eğitir (eğitim süresini de yazar).
  2) VAL'dan --n-test aday kırpımı alır.
  3) Adaya göre ölçer: (a) özellik çıkarma ms, (b) tek aday tahmini ms (hatta olduğu gibi,
     aday aday), (c) toplu tahmin ms (aday başına, hepsi bir arada).
  4) Kare başına süreyi hesaplar: --candidates aday x (özellik + tahmin).
Test parçasına dokunmaz.

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.machine_learning.predict_time --negatives experiments\\results\\negatives\\detectf_train_g3_all.csv experiments\\results\\negatives\\detectf_val_g3_.csv
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from src.feature_extraction.features import FEATURE_NAMES, extract_features
from src.machine_learning.dataset_index import (RAW_DIR, SPLIT_FILE, build_index,
                                                load_crop, load_negatives, load_split,
                                                select)
from src.machine_learning.train_experiment import build_xy, make_model

RESULTS_DIR = Path("experiments/results")


def ms(seconds):
    return seconds * 1000.0


def main(argv=None):
    p = argparse.ArgumentParser(description="Tahmin süresi ölçümü")
    p.add_argument("--algos", nargs="+", choices=["svm", "rf", "knn"], default=["svm", "rf", "knn"])
    p.add_argument("--features", nargs="+", choices=list(FEATURE_NAMES), default=["hog", "hsv"])
    p.add_argument("--negatives", nargs="+", default=None,
                   help="sınıf 0 CSV dosya(lar)ı (hem eğitim hem ölçüm adayları için)")
    p.add_argument("--min-side", type=int, default=20)
    p.add_argument("--n-test", type=int, default=300, help="süre ölçümünde kullanılacak aday sayısı")
    p.add_argument("--candidates", type=int, default=299,
                   help="kare başına aday sayısı (make_negatives ortalaması ≈ 299)")
    p.add_argument("--max-train", type=int, default=None,
                   help="eğitim kutusu sayısını sınırla (hızlı deneme için; KNN süresi buna bağlı)")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    rows = build_index(args.raw)
    split = load_split(args.split_file)

    tr = select(rows, split, "train", None, None, args.min_side)
    va = select(rows, split, "val", None, None, args.min_side)
    if args.negatives:
        tr += load_negatives(args.negatives, ["train"], None, None, args.min_side)
        va += load_negatives(args.negatives, ["val"], None, None, args.min_side)
    if args.max_train and len(tr) > args.max_train:
        tr = rng.sample(tr, args.max_train)
    print(f"Eğitim kutusu: {len(tr)}   Ölçüm aday havuzu (val): {len(va)}")

    print("Eğitim özellikleri çıkarılıyor...")
    X, y, _, _ = build_xy(tr, args.features, args.raw)

    rng.shuffle(va)
    crops = []
    for r in va:
        c = load_crop(r, args.raw)
        if c is not None:
            crops.append(c)
        if len(crops) >= args.n_test:
            break
    if not crops:
        raise SystemExit("Ölçüm için kırpım okunamadı.")

    # (a) özellik çıkarma süresi: aday başına
    extract_features(crops[0], args.features)  # ısınma
    t0 = time.perf_counter()
    feats = [extract_features(c, args.features) for c in crops]
    feat_ms = ms(time.perf_counter() - t0) / len(crops)
    Xc = np.array(feats)
    print(f"\nÖzellik çıkarma: {feat_ms:.2f} ms / aday  ({len(crops)} aday, {'+'.join(args.features)})")

    results = {"features": args.features, "n_train": int(len(y)), "n_test_candidates": len(crops),
               "candidates_per_frame": args.candidates, "feature_ms": feat_ms, "algos": {}}
    print(f"\n{'algo':6s}{'eğitim s':>10s}{'tek ms':>9s}{'toplu ms':>10s}{'güven ms':>10s}"
          f"{'kare(tek)':>11s}{'kare(toplu)':>13s}")
    for algo in args.algos:
        t0 = time.perf_counter()
        m = make_model(algo).fit(X, y)
        fit_s = time.perf_counter() - t0

        m.predict(Xc[:1])  # ısınma
        t0 = time.perf_counter()
        for i in range(len(Xc)):
            m.predict(Xc[i:i + 1])
        single_ms = ms(time.perf_counter() - t0) / len(Xc)

        t0 = time.perf_counter()
        m.predict(Xc)
        batch_ms = ms(time.perf_counter() - t0) / len(Xc)

        conf_ms = None
        if hasattr(m, "predict_with_confidence"):
            try:
                m.predict_with_confidence(Xc[:1])
                t0 = time.perf_counter()
                for i in range(len(Xc)):
                    m.predict_with_confidence(Xc[i:i + 1])
                conf_ms = ms(time.perf_counter() - t0) / len(Xc)
            except Exception as e:  # imza farklıysa bu sütunu atla
                print(f"  ({algo}: predict_with_confidence ölçülemedi: {e})")

        frame_single = args.candidates * (feat_ms + single_ms)
        frame_batch = args.candidates * (feat_ms + batch_ms)
        conf_txt = f"{conf_ms:10.2f}" if conf_ms is not None else f"{'-':>10s}"
        print(f"{algo:6s}{fit_s:10.1f}{single_ms:9.3f}{batch_ms:10.3f}{conf_txt}"
              f"{frame_single:11.0f}{frame_batch:13.0f}")
        results["algos"][algo] = {"fit_s": fit_s, "predict_single_ms": single_ms,
                                  "predict_batch_ms": batch_ms, "predict_conf_single_ms": conf_ms,
                                  "frame_ms_single": frame_single, "frame_ms_batch": frame_batch}

    print(f"\nKare süresi = {args.candidates} aday x (özellik + tahmin), ms. Hedef: <= 50 ms/kare.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "predict_time.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Sonuç yazıldı: {out}")


if __name__ == "__main__":
    main()
