"""Uçtan uca hat: kare → detect → kes → özellik → sınıflandır → çiz.

Kayıtlı oturumlarda çalışır. Her aşamanın süresi ayrı ölçülür (FPS ve gecikme için)
ve sonuç etiketlerle karşılaştırılır (uçtan uca precision / recall).

Uçtan uca doğru (TP): kutu bir levhayla IoU >= 0,5 VE sınıf doğru.
  - Kutu doğru, sınıf yanlış → hem FP hem FN sayılır (ayrıca "yanlış sınıf" olarak raporlanır).
  - Sınıf 0 ("levha değil") tahmin edilen adaylar atılır, çizilmez.
  - Ayrım ve küçük levha kuralları eval_detection.py ile aynı (varsayılan parça: val).

Kullanım (repo kökünden):
  python -m src.integration.pipeline --model rf_hog-hsv --detector oracle --weather ClearNoon --blur 0 --step 5
  python -m src.integration.pipeline --model rf_hog-hsv --detector src.image_processing.detect:detect --save-frames 30

Çıktı: experiments/results/pipeline/<tag>/
  summary.json   uçtan uca sonuçlar, karmaşıklık matrisi, aşama süreleri
  frames.csv     her kare: aday sayısı, TP/FP/FN, aşama süreleri (ms)
  img/*.jpg      (--save-frames ile) kutu ve sınıf adı çizilmiş kareler
  preds.jsonl    (--log-preds ile) eşik uygulanmadan önceki tahminler; eşik analizi için:
                 python -m src.evaluation.pr_curve <tag>
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.detection_metrics import iou, match_boxes, precision_recall_f1
from src.evaluation.eval_detection import iter_sessions, load_detector, short_side
from src.feature_extraction.preprocess import crop, read_image, write_image
from src.machine_learning.base_classifier import SINIF_ADLARI
from src.machine_learning.dataset_index import SPLIT_FILE, load_split
from src.machine_learning.train_experiment import extract_features, make_model
from src.evaluation.detection_metrics import NMS_CONTAIN, NMS_IOU, iou, match_boxes, nms, precision_recall_f1

RAW_DIR = Path("data/raw")
MODELS_DIR = Path("experiments/models")
RESULTS_DIR = Path("experiments/results/pipeline")
STAGES = ("detect", "features", "predict")
GATE_TAU = 0.5   # kapının "levha değil" güveni bunu geçerse aday atılır (cascade_eval ile seçildi)

# Çizim renkleri (BGR), sınıf numarasına göre
COLORS = {1: (40, 40, 220), 2: (0, 140, 255), 3: (200, 200, 200),
          4: (220, 120, 0), 5: (60, 200, 255)}


# ---------------------------------------------------------------- model
def load_model(name):
    meta = json.loads((MODELS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    model = type(make_model(meta["algo"])).load(MODELS_DIR / f"{name}.joblib")
    if meta["algo"] == "rf":
        # Eğitimde n_jobs=-1 hızlandırır, ama tahminde her çağrıya ~30 ms iş parçacığı
        # başlatma yükü ekler. Kare başına tek çağrı yaptığımız için tek çekirdek daha hızlı.
        model.model.set_params(n_jobs=1)
    return model, meta


def run_frame(img, signs, detect, model, features, min_side, min_conf, log=None,
              nms_iou=NMS_IOU, nms_contain=NMS_CONTAIN, gate=None, gate_tau=GATE_TAU):
    """Bir kareyi hattan geçirir. Dönüş: (sonuçlar, aday sayısı, süreler ms).
    sonuç: {"box", "cls", "conf"} (sınıf 0 ve düşük güvenliler atılmış, sonra NMS).
    log: liste verilirse, eşik, sınıf 0 elemesi ve NMS'ten ÖNCEKİ bütün tahminler buna eklenir.
    nms_iou: 0 ya da daha küçükse NMS uygulanmaz.
    gate: (model, özellik adları) verilirse kaskad: önce ucuz kapı (ör. sadece HSV),
          "levha değil" güveni >= gate_tau olan aday pahalı özelliklere hiç gitmez.
          Kapı süresi "features" içinde sayılır."""
    t = {}
    t0 = time.perf_counter()
    cands = [list(map(float, b)) for b in detect(img, signs)]
    cands = [b for b in cands if short_side(b) >= min_side]
    t["detect"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    boxes, crops = [], []
    for b in cands:
        c = crop(img, b)
        if c is not None:
            boxes.append(b)
            crops.append(c)
    if gate is not None and crops:
        g_model, g_features = gate
        Xg = np.array([extract_features(c, g_features) for c in crops])
        i0 = list(g_model.model.classes_).index(0)          # "levha değil" sütunu
        keep = g_model.model.predict_proba(Xg)[:, i0] < gate_tau
        boxes = [b for b, k in zip(boxes, keep) if k]
        crops = [c for c, k in zip(crops, keep) if k]
    X = [extract_features(c, features) for c in crops]
    t["features"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = []
    if X:
        cls, conf = model.predict_with_confidence(np.array(X))
        if log is not None:
            log.extend({"box": b, "cls": int(c), "conf": float(p)}
                       for b, c, p in zip(boxes, cls, conf))
        out = [{"box": b, "cls": int(c), "conf": float(p)}
               for b, c, p in zip(boxes, cls, conf) if c != 0 and p >= min_conf]
        if nms_iou > 0 and out:
            keep = nms([o["box"] for o in out], [o["conf"] for o in out], nms_iou, nms_contain)
            out = [out[i] for i in keep]
    t["predict"] = time.perf_counter() - t0
    return out, len(cands), {k: v * 1000 for k, v in t.items()}

def score_frame(gt, ignore, preds, thr, min_side):
    """Uçtan uca TP/FP/FN + eşleşen (gerçek, tahmin) sınıf çiftleri."""
    _, _, _, matches = match_boxes([g["box"] for g in gt], [p["box"] for p in preds], thr)
    pairs = [(gt[i]["cls"], preds[j]["cls"]) for i, j, _ in matches]
    correct = sum(a == b for a, b in pairs)
    matched_p = {j for _, j, _ in matches}
    fp_loc = 0
    for j, p in enumerate(preds):
        if j in matched_p or short_side(p["box"]) < min_side:
            continue
        if any(iou(p["box"], b) >= thr for b in ignore):
            continue
        fp_loc += 1
    wrong = len(pairs) - correct
    hit = {i for (i, j, _), (a, b) in zip(matches, pairs) if a == b}
    return correct, fp_loc + wrong, len(gt) - correct, wrong, pairs, hit


def draw(img, preds, gt, font_scale=1, thick=1):
    """font_scale / thick: yazı boyutu ve kalınlığı (demo 1080p'de büyük verir; varsayılan değerlendirme için)."""
    out = img.copy()
    for g in gt:                                     # gerçek levhalar: ince yeşil
        x1, y1, x2, y2 = map(int, g["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 1)
    for p in preds:                                  # tahminler: kalın, sınıf rengi
        x1, y1, x2, y2 = map(int, p["box"])
        col = COLORS.get(p["cls"], (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, thick + 1)
        text = f"{SINIF_ADLARI[p['cls']]} {p['conf']:.2f}"
        text = text.encode("ascii", "ignore").decode()  # cv2.putText Türkçe harf çizemez
        cv2.putText(out, text, (x1, max(int(24 * font_scale), y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, col, thick, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- ana döngü
def main(argv=None):
    p = argparse.ArgumentParser(description="Uçtan uca hat (kayıtlı oturumlarda)")
    p.add_argument("--model", required=True, help="experiments/models/<ad> (uzantısız)")
    p.add_argument("--detector", default="oracle")
    p.add_argument("--part", default="val", choices=["train", "val", "test", "trainval"])
    p.add_argument("--weather", nargs="+", default=None)
    p.add_argument("--blur", type=float, default=None)
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--min-conf", type=float, default=0.0, help="bu güvenin altındaki tahminleri at")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--save-frames", type=int, default=0, help="çizilip kaydedilecek kare sayısı")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--tag", default=None)
    p.add_argument("--log-preds", action="store_true",help="eşik öncesi tahminleri preds.jsonl'e yaz (src.evaluation.pr_curve için)")
    p.add_argument("--nms-iou", type=float, default=NMS_IOU,
                   help="NMS: bu kadar örtüşen tahminlerden en emini kalır (0 = NMS kapalı)")
    p.add_argument("--nms-contain", type=float, default=NMS_CONTAIN,
                   help="NMS: küçük kutunun bu oranı büyüğün içindeyse de aynı nesne sayılır")
    p.add_argument("--gate", default=None, help="kaskad kapısı modeli (ör. rf_gate_hsv); boşsa kapı yok")
    p.add_argument("--gate-tau", type=float, default=GATE_TAU,
                   help="kapı eşiği: 'levha değil' güveni bunu geçen aday elenir")
    args = p.parse_args(argv)

    model, meta = load_model(args.model)
    gate = None
    if args.gate:
        g_model, g_meta = load_model(args.gate)
        gate = (g_model, g_meta["features"])
    detect = load_detector(args.detector)
    parts = {"train", "val"} if args.part == "trainval" else {args.part}
    if parts & set(meta["trained_on"]["parts"]):
        print("UYARI: model bu parçanın levhalarıyla eğitildi, sonuç iyimser olur.")
    split = load_split(SPLIT_FILE)
    det_name = args.detector.split(":")[0].split(".")[-1]
    tag = args.tag or f"{args.model}_{det_name}_{args.part}"
    out_dir = RESULTS_DIR / tag
    (out_dir / "img").mkdir(parents=True, exist_ok=True)

    totals = defaultdict(lambda: [0, 0, 0, 0])      # grup -> [tp, fp, fn, yanlış sınıf]
    confusion = defaultdict(int)                     # (gerçek, tahmin) -> adet
    times = {s: [] for s in STAGES}
    rows, saved = [], 0
    log_file = open(out_dir / "preds.jsonl", "w", encoding="utf-8") if args.log_preds else None

    sessions = list(iter_sessions(args.raw, args.weather, args.blur))
    print(f"{len(sessions)} oturum · model {args.model} ({meta['algo']}, {meta['features']}) · "
          f"tespit {args.detector} · parça {args.part}")

    for n, (sdir, smeta) in enumerate(sessions, 1):
        cond = f"{smeta['weather']} b{smeta['motion_blur']:g}"
        for lf in sorted((sdir / "labels").glob("*.json"))[::args.step]:
            signs = json.loads(lf.read_text(encoding="utf-8"))["signs"]
            gt, ignore = [], []
            for s in signs:
                if split.get(s["key"]) in parts and short_side(s["box"]) >= args.min_side:
                    gt.append(s)
                else:
                    ignore.append(s["box"])
            img = read_image(sdir / "rgb" / f"{lf.stem}.jpg", cv2.IMREAD_COLOR)
            if img is None:
                continue

            raw = [] if log_file else None
            preds, n_cand, t = run_frame(img, signs, detect, model, meta["features"],
                                         args.min_side, args.min_conf, log=raw,
                                         nms_iou=args.nms_iou, nms_contain=args.nms_contain,
                                         gate=gate, gate_tau=args.gate_tau)
            if log_file:
                # Levha sınıfı tahminlerinin hepsi + levhaya değen sınıf 0 tahminleri
                boxes = [s["box"] for s in signs]
                keep = [[*map(round, r["box"]), r["cls"], round(r["conf"], 4)] for r in raw
                        if r["cls"] != 0 or any(iou(r["box"], b) >= 0.3 for b in boxes)]
                log_file.write(json.dumps({
                    "session": sdir.name, "frame": lf.stem,
                    "gt": [[*s["box"], s["cls"]] for s in gt], "ignore": ignore,
                    "preds": keep}) + "\n")
            
            
            tp, fp, fn, wrong, pairs, hit = score_frame(gt, ignore, preds, args.iou, args.min_side)
            for a, b in pairs:
                confusion[(a, b)] += 1
            for group in ("TÜMÜ", f"koşul: {cond}"):
                for k, v in enumerate((tp, fp, fn, wrong)):
                    totals[group][k] += v
            for i, g in enumerate(gt):
                totals[f"sınıf: {g['name']}"][0 if i in hit else 2] += 1
            for s in STAGES:
                times[s].append(t[s])
            rows.append([sdir.name, smeta["weather"], smeta["motion_blur"], lf.stem, n_cand,
                         len(preds), tp, fp, fn] + [round(t[s], 2) for s in STAGES]
                        + [round(sum(t.values()), 2)])

            if saved < args.save_frames and (gt or preds):
                write_image(out_dir / "img" / f"{sdir.name}_{lf.stem}.jpg", draw(img, preds, gt))
                saved += 1
        print(f"  {n}/{len(sessions)} {sdir.name}")

    # ---------------------------------------------------------------- rapor
    print(f"\n{'grup':30s}{'TP':>6s}{'FP':>6s}{'FN':>6s}{'y.sınıf':>8s}{'prec':>7s}{'recall':>7s}{'F1':>7s}")
    summary = {}
    for group in sorted(totals, key=lambda g: (g != "TÜMÜ", g)):
        tp, fp, fn, wrong = totals[group]
        pr, rc, f1 = precision_recall_f1(tp, fp, fn)
        if group.startswith("sınıf"):
            print(f"{group:30s}{tp:6d}{'':6s}{fn:6d}{'':8s}{'  -':>7s}{rc:7.3f}{'  -':>7s}")
            summary[group] = {"tp": tp, "fn": fn, "recall": rc}
        else:
            print(f"{group:30s}{tp:6d}{fp:6d}{fn:6d}{wrong:8d}{pr:7.3f}{rc:7.3f}{f1:7.3f}")
            summary[group] = {"tp": tp, "fp": fp, "fn": fn, "wrong_class": wrong,
                              "precision": pr, "recall": rc, "f1": f1}

    labels = sorted({a for a, _ in confusion} | {b for _, b in confusion})
    print("\nKarmaşıklık matrisi (eşleşen kutular; satır = gerçek, sütun = tahmin):")
    print(" " * 14 + "".join(f"{SINIF_ADLARI[c][:9]:>10s}" for c in labels))
    for a in labels:
        print(f"{SINIF_ADLARI[a][:13]:14s}" + "".join(f"{confusion[(a, b)]:10d}" for b in labels))

    timing = {}
    total = np.sum([times[s] for s in STAGES], axis=0) if rows else np.zeros(1)
    print(f"\n{'aşama':10s}{'ort ms':>9s}{'medyan':>9s}{'%95':>9s}{'en kötü':>9s}")
    for s, arr in [(s, np.array(times[s])) for s in STAGES] + [("TOPLAM", total)]:
        timing[s] = {"mean_ms": float(arr.mean()), "median_ms": float(np.median(arr)),
                     "p95_ms": float(np.percentile(arr, 95)), "max_ms": float(arr.max())}
        print(f"{s:10s}{arr.mean():9.1f}{np.median(arr):9.1f}{np.percentile(arr, 95):9.1f}{arr.max():9.1f}")
    fps = 1000 / total.mean() if total.mean() > 0 else float("inf")
    print(f"Ortalama ~{fps:.1f} FPS (görüntü okuma hariç) · kare: {len(rows)} · "
          f"karede ort. aday: {np.mean([r[4] for r in rows]):.1f}")

    result = {"model": args.model, "model_meta": meta, "detector": args.detector,
              "part": args.part, "weather": args.weather, "blur": args.blur,
              "min_conf": args.min_conf, "nms": [args.nms_iou, args.nms_contain],"gate": [args.gate, args.gate_tau], "step": args.step, "frames": len(rows),
              "groups": summary,
              "confusion": {f"{SINIF_ADLARI[a]} -> {SINIF_ADLARI[b]}": v
                            for (a, b), v in sorted(confusion.items())},
              "timing": timing, "fps_mean": fps}
    (out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    with open(out_dir / "frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session", "weather", "blur", "frame", "n_candidates", "n_kept", "tp", "fp",
                    "fn"] + [f"t_{s}_ms" for s in STAGES] + ["t_total_ms"])
        w.writerows(rows)
    if log_file:
        log_file.close()
        print(f"Tahmin kaydı: {out_dir / 'preds.jsonl'}  →  python -m src.evaluation.pr_curve {tag}")
    print(f"Sonuç: {out_dir}  ({saved} kare çizildi)")


if __name__ == "__main__":
    main()