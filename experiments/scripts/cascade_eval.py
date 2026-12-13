"""Kaskad deneyi: pahalı özellikten (HOG) önce ucuz bir kapı (sadece HSV) adayları elerse
ne kadar hız kazanırız, kaç levha kaybederiz?

Fikir (Viola–Jones kaskadı): havalimanı güvenliği gibi; herkes önce hızlı metal dedektöründen
geçer, sadece öten detaylı aranır. Burada hızlı kapı = HSV modeli, detaylı arama = HOG+HSV modeli.

Her aday için İKİ modelin kararını da bir kez hesaplarız, sonra farklı τ (tau) değerlerini
çevrim dışı deneriz: kapının "levha değil" güveni >= τ olan aday atılır, kalanlar asıl modele gider.

Kullanım (repo kökünden):
  python -m experiments.scripts.cascade_eval --model rf_karma --gate rf_gate_hsv
"""
import argparse
import json
import time
import sys
from collections import defaultdict

import cv2
import numpy as np

from src.evaluation.detection_metrics import NMS_CONTAIN, NMS_IOU, nms, precision_recall_f1
from src.evaluation.eval_detection import iter_sessions, load_detector, short_side
from src.feature_extraction.features import extract_features
from src.feature_extraction.preprocess import crop, read_image
from src.integration.pipeline import RAW_DIR, load_model, score_frame
from src.machine_learning.dataset_index import SPLIT_FILE, load_split

TAUS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)


def collect(args, model, meta, gate, gate_meta, detect, split):
    """Her kare için: gerçek levhalar, yok sayılacaklar ve her adayın iki model kararı."""
    i0 = list(gate.model.classes_).index(0)      # kapı modelinde "levha değil" sütunu
    frames, t_gate, t_full, n_crops = [], 0.0, 0.0, 0
    for sdir, _ in iter_sessions(args.raw, args.weather, args.blur):
        for lf in sorted((sdir / "labels").glob("*.json"))[::args.step]:
            signs = json.loads(lf.read_text(encoding="utf-8"))["signs"]
            gt = [s for s in signs if split.get(s["key"]) == args.part and short_side(s["box"]) >= args.min_side]
            ignore = [s["box"] for s in signs if s not in gt]
            img = read_image(sdir / "rgb" / f"{lf.stem}.jpg", cv2.IMREAD_COLOR)
            if img is None:
                continue
            boxes, crops = [], []
            for b in detect(img, signs):
                b = list(map(float, b))
                c = crop(img, b) if short_side(b) >= args.min_side else None
                if c is not None:
                    boxes.append(b)
                    crops.append(c)
            cands = []
            if crops:
                t0 = time.perf_counter()
                Xg = np.array([extract_features(c, gate_meta["features"]) for c in crops])
                p0 = gate.model.predict_proba(Xg)[:, i0]
                t1 = time.perf_counter()
                Xf = np.array([extract_features(c, meta["features"]) for c in crops])
                cls, conf = model.predict_with_confidence(Xf)
                t2 = time.perf_counter()
                t_gate += t1 - t0
                t_full += t2 - t1
                n_crops += len(crops)
                cands = list(zip(boxes, p0, cls, conf))
            frames.append((gt, ignore, cands))
        print(f"  {sdir.name}")
    return frames, 1000 * t_gate / max(n_crops, 1), 1000 * t_full / max(n_crops, 1)


def evaluate(frames, tau, args):
    """τ ile kapıyı uygula, kalanları asıl modelin kararıyla puanla."""
    tp = fp = fn = n_all = n_kept = 0
    for gt, ignore, cands in frames:
        kept = [c for c in cands if c[1] < tau]          # kapıdan geçenler
        n_all += len(cands)
        n_kept += len(kept)
        preds = [{"box": b, "cls": int(k), "conf": float(p)} for b, _, k, p in kept if k != 0]
        if preds:
            keep = nms([p["box"] for p in preds], [p["conf"] for p in preds], NMS_IOU, NMS_CONTAIN)
            preds = [preds[i] for i in keep]
        a, b, c, *_ = score_frame(gt, ignore, preds, args.iou, args.min_side)
        tp, fp, fn = tp + a, fp + b, fn + c
    return tp, fp, fn, n_all, n_kept

def trim(model, n):
    """RF'nin ilk n ağacını bırakır. Ağaçlar birbirinden bağımsız eğitildiği için ilk n ağaç da
    geçerli bir n ağaçlı orman olur: yeniden eğitmeden 'daha az ağaç ne kaybettirir?' sorusunu ölçeriz."""
    if n and n < len(model.model.estimators_):
        model.model.estimators_ = model.model.estimators_[:n]
        model.model.n_estimators = n

def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")   # Windows'ta yönlendirilen çıktıda τ, ← gibi karakterler çökertmesin
    p = argparse.ArgumentParser(description="Kaskad (HSV kapısı) deneyi")
    p.add_argument("--model", required=True, help="asıl model (ör. rf_karma)")
    p.add_argument("--gate", required=True, help="kapı modeli (ör. rf_gate_hsv)")
    p.add_argument("--detector", default="src.image_processing.detect:detect")
    p.add_argument("--part", default="val", choices=["train", "val"])
    p.add_argument("--weather", nargs="+", default=["ClearNoon"])
    p.add_argument("--blur", type=float, default=0.0)
    p.add_argument("--step", type=int, default=5)
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--gate-trees", type=int, default=None, help="kapı RF'sinin ilk N ağacını kullan")
    p.add_argument("--model-trees", type=int, default=None, help="asıl RF'nin ilk N ağacını kullan")
    args = p.parse_args(argv)

    model, meta = load_model(args.model)
    gate, gate_meta = load_model(args.gate)
    trim(model, args.model_trees)
    trim(gate, args.gate_trees)
    frames, ms_gate, ms_full = collect(args, model, meta, gate, gate_meta,
                                       load_detector(args.detector), load_split(SPLIT_FILE))
    n = len(frames)
    import pickle   # pahalı kısmı (tespit + iki model) bir kez hesapla, τ denemelerinde tekrar kullan
    with open("experiments/results/pipeline/cascade_cache.pkl", "wb") as f:
        pickle.dump((frames, ms_gate, ms_full), f)
    print(f"\n{n} kare · aday başına: kapı {ms_gate:.3f} ms, asıl yol {ms_full:.3f} ms")
    print(f"{'τ':>6s}{'elenen%':>9s}{'aday/kare':>11s}{'TP':>5s}{'FP':>5s}{'FN':>5s}{'F1':>7s}{'tahmini ms':>12s}")
    rows = [("kapı yok", 2.0)] + [(f"{t:.2f}", t) for t in TAUS]
    for label, tau in rows:
        tp, fp, fn, n_all, n_kept = evaluate(frames, tau, args)
        _, _, f1 = precision_recall_f1(tp, fp, fn)
        gate_cost = 0 if tau > 1 else n_all * ms_gate       # kapı yoksa kapı maliyeti de yok
        est = (gate_cost + n_kept * ms_full) / n             # features + predict, kare başına
        print(f"{label:>8s}{100 * (1 - n_kept / max(n_all, 1)):7.1f}{n_kept / n:11.1f}"
              f"{tp:5d}{fp:5d}{fn:5d}{f1:7.3f}{est:12.1f}")


if __name__ == "__main__":
    main()