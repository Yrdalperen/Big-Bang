"""Tespit değerlendirmesi: kayıtlı oturumlarda detect() çıktısını etiketlerle karşılaştırır.

Ölçülenler:
  - Kare bazında TP / FP / FN -> precision, recall, F1 (IoU >= 0,5)
  - Koşul (hava + blur), harita, sınıf ve levha boyutuna göre ayrı tablolar
  - Levha bazında: bir levha oturum boyunca EN AZ BİR KARede bulundu mu?
  - Süre: kare başına detect() süresi (ms), ortalama / medyan / %95, FPS

Kurallar:
  - Sadece seçilen ayrım parçasının (varsayılan: val) levhaları sayılır.
    Diğer parçaların levhaları "yok sayılır": onlara denk gelen tespit ne TP ne FP olur.
  - Kısa kenarı --min-side'dan küçük etiketler de yok sayılır.
    Eşleşmeyen küçük tespitler de FP sayılmaz.

Kullanım (repo kökünden):
  python -m src.evaluation.eval_detection --detector oracle --step 5
  python -m src.evaluation.eval_detection --detector src.image_processing.detect:detect --weather ClearNoon --blur 0

--detector:
  oracle   etiket kutularının aynısını döndürür (kontrol: P = R = 1 olmalı)
  noisy    etiket kutularını kaydırır ve rastgele yanlış kutular ekler (kontrol: P, R < 1)
  modul:fonksiyon   gerçek tespit, ör. src.image_processing.detect:detect
                    imza: detect(img_bgr) -> [[x1, y1, x2, y2], ...]
"""
import argparse
import csv
import importlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.detection_metrics import iou, match_boxes, precision_recall_f1
from src.feature_extraction.preprocess import read_image
from src.machine_learning.dataset_index import SPLIT_FILE, load_split

RAW_DIR = Path("data/raw")
RESULTS_DIR = Path("experiments/results/detection")
BIG_SIDE = 30  # kısa kenarı >= 30 px olan levha "büyük", altı "küçük"


def short_side(box):
    return min(box[2] - box[0], box[3] - box[1])


# ---------------------------------------------------------------- tespit seçimi
def load_detector(name, seed=0):
    """Dönüş: f(img, signs) -> kutular. 'signs' sadece kontrol tespitleri için kullanılır."""
    if name == "oracle":
        return lambda img, signs: [s["box"] for s in signs]
    if name == "noisy":
        rng = random.Random(seed)

        def noisy(img, signs):
            out = []
            for s in signs:
                if rng.random() < 0.2:          # %20 levhayı kaçır
                    continue
                x1, y1, x2, y2 = s["box"]
                d = 0.15 * (x2 - x1)           # kutuyu genişliğin %15'i kadar kaydır
                out.append([x1 + d, y1, x2 + d, y2])
            for _ in range(rng.randint(0, 2)):  # 0-2 rastgele yanlış kutu
                x, y = rng.uniform(0, 1200), rng.uniform(0, 650)
                out.append([x, y, x + 40, y + 40])
            return out
        return noisy
    module, func = name.split(":")
    detect = getattr(importlib.import_module(module), func)
    return lambda img, signs: detect(img)


# ---------------------------------------------------------------- veri
def iter_sessions(raw_dir, weather=None, blur=None):
    for s in sorted(Path(raw_dir).iterdir()):
        meta_file = s / "meta.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if weather and meta["weather"] not in weather:
            continue
        if blur is not None and abs(meta["motion_blur"] - blur) > 1e-6:
            continue
        yield s, meta


# ---------------------------------------------------------------- tek kare
def evaluate_frame(gt, ignore, dets, thr, min_side):
    """gt: sayılan etiketler, ignore: yok sayılan kutular, dets: tespit kutuları.
    Dönüş: tp, fp, fn, eşleşen gt indeksleri."""
    tp, _, fn, matches = match_boxes([g["box"] for g in gt], dets, thr)
    matched_d = {j for _, j, _ in matches}
    fp = 0
    for j, d in enumerate(dets):
        if j in matched_d:
            continue
        if short_side(d) < min_side:
            continue                          # küçük tespit: etiketi de olmayabilir
        if any(iou(d, b) >= thr for b in ignore):
            continue                          # başka parçanın ya da küçük bir levhanın üstünde
        fp += 1
    return tp, fp, fn, {i for i, _, _ in matches}


# ---------------------------------------------------------------- ana döngü
def main(argv=None):
    p = argparse.ArgumentParser(description="Tespit değerlendirmesi (kayıtlı oturumlarda)")
    p.add_argument("--detector", default="oracle")
    p.add_argument("--part", default="val", choices=["train", "val", "test", "trainval"],
                   help="Hangi ayrım parçasının levhaları sayılsın (test sadece en sonda!)")
    p.add_argument("--weather", nargs="+", default=None)
    p.add_argument("--blur", type=float, default=None)
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--step", type=int, default=1, help="her N. kareyi kullan (hız için)")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    p.add_argument("--tag", default=None, help="sonuç dosyası adı (varsayılan: tespit adı)")
    args = p.parse_args(argv)

    parts = {"train", "val"} if args.part == "trainval" else {args.part}
    split = load_split(args.split_file)
    detect = load_detector(args.detector)
    tag = args.tag or args.detector.split(":")[0].split(".")[-1]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    totals = defaultdict(lambda: [0, 0, 0])          # grup -> [tp, fp, fn]
    seen_signs, found_signs = set(), set()           # (oturum, key)
    times, rows = [], []

    sessions = list(iter_sessions(args.raw, args.weather, args.blur))
    if not sessions:
        raise SystemExit("Seçime uyan oturum yok (--raw, --weather, --blur'u kontrol et).")
    print(f"{len(sessions)} oturum, parça: {args.part}, tespit: {args.detector}")

    for n, (sdir, meta) in enumerate(sessions, 1):
        cond = f"{meta['weather']} b{meta['motion_blur']:g}"
        labels = sorted((sdir / "labels").glob("*.json"))[::args.step]
        for lf in labels:
            signs = json.loads(lf.read_text(encoding="utf-8"))["signs"]
            gt, ignore = [], []
            for s in signs:
                counted = split.get(s["key"]) in parts and short_side(s["box"]) >= args.min_side
                (gt if counted else ignore).append(s if counted else s["box"])

            img = read_image(sdir / "rgb" / f"{lf.stem}.jpg", cv2.IMREAD_COLOR)
            if img is None:
                print(f"  okunamadı: {sdir.name}/{lf.stem}.jpg")
                continue
            t0 = time.perf_counter()
            dets = [list(map(float, d)) for d in detect(img, signs)]
            dt = (time.perf_counter() - t0) * 1000
            times.append(dt)

            tp, fp, fn, hit = evaluate_frame(gt, ignore, dets, args.iou, args.min_side)
            for group in ("TÜMÜ", f"koşul: {cond}", f"harita: {meta['map']}"):
                for k, v in enumerate((tp, fp, fn)):
                    totals[group][k] += v
            for i, g in enumerate(gt):           # sınıf ve boyut: sadece recall anlamlı
                size = "büyük" if short_side(g["box"]) >= BIG_SIDE else "küçük"
                for group in (f"sınıf: {g['name']}", f"boyut: {size}"):
                    totals[group][0 if i in hit else 2] += 1
                seen_signs.add((sdir.name, g["key"]))
                if i in hit:
                    found_signs.add((sdir.name, g["key"]))

            rows.append([sdir.name, meta["map"], meta["weather"], meta["motion_blur"], lf.stem,
                         len(gt), len(dets), tp, fp, fn, round(dt, 2)])
        print(f"  {n}/{len(sessions)} {sdir.name}")

    # ---------------------------------------------------------------- rapor
    print(f"\n{'grup':32s}{'TP':>7s}{'FP':>7s}{'FN':>7s}{'prec':>8s}{'recall':>8s}{'F1':>7s}")
    summary = {}
    for group in sorted(totals, key=lambda g: (g != "TÜMÜ", g)):
        tp, fp, fn = totals[group]
        pr, rc, f1 = precision_recall_f1(tp, fp, fn)
        only_recall = group.startswith(("sınıf", "boyut"))
        pr_txt = "    -   " if only_recall else f"{pr:8.3f}"
        f1_txt = "     -" if only_recall else f"{f1:7.3f}"
        print(f"{group:32s}{tp:7d}{fp if not only_recall else 0:7d}{fn:7d}{pr_txt}{rc:8.3f}{f1_txt}")
        summary[group] = {"tp": tp, "fp": fp, "fn": fn, "recall": rc,
                          **({} if only_recall else {"precision": pr, "f1": f1})}

    sign_recall = len(found_signs) / len(seen_signs) if seen_signs else 0.0
    t = np.array(times)
    timing = {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
              "p95_ms": float(np.percentile(t, 95)), "max_ms": float(t.max()),
              "fps_mean": float(1000 / t.mean()) if t.mean() > 0 else None}
    n_frames = len(rows)
    print(f"\nLevha bazında (oturumda en az bir kez bulundu): "
          f"{len(found_signs)}/{len(seen_signs)} = {sign_recall:.3f}")
    print(f"Kare: {n_frames}   karede ort. tespit: {sum(r[6] for r in rows) / max(n_frames, 1):.1f}")
    print(f"detect() süresi: ort {timing['mean_ms']:.1f} ms · medyan {timing['median_ms']:.1f} · "
          f"%95 {timing['p95_ms']:.1f} · en kötü {timing['max_ms']:.1f} · "
          f"~{timing['fps_mean'] or 0:.0f} FPS (sadece tespit)")

    result = {"detector": args.detector, "part": args.part, "weather": args.weather,
              "blur": args.blur, "min_side": args.min_side, "iou": args.iou, "step": args.step,
              "frames": n_frames, "groups": summary,
              "sign_level": {"found": len(found_signs), "seen": len(seen_signs), "recall": sign_recall},
              "timing": timing}
    (RESULTS_DIR / f"{tag}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    with open(RESULTS_DIR / f"{tag}_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "map", "weather", "blur", "frame",
                    "n_gt", "n_det", "tp", "fp", "fn", "t_detect_ms"])
        w.writerows(rows)
    print(f"Sonuç: {RESULTS_DIR / tag}.json ve {tag}_frames.csv")


if __name__ == "__main__":
    main()