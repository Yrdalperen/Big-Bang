"""Güven eşiği analizi: pipeline'ı yeniden çalıştırmadan bütün eşikleri dener.

Girdi: pipeline --log-preds ile yazılmış preds.jsonl (eşik öncesi tahminler + etiketler).
Puanlama pipeline.py ile aynı kurallarla yapılır:
  - TP: kutu bir levhayla IoU >= --iou VE sınıf doğru
  - Kutu doğru ama sınıf yanlış: hem FP hem FN
  - Eşleşmeyen tahmin FP; ama kısa kenarı --min-side'dan küçükse ya da yok sayılan bir
    kutunun (başka parçanın levhası, küçük levha) üstündeyse sayılmaz.

Çıktılar:
  1) Eşik tablosu (tek eşik, bütün sınıflar): TP, FP, FN, precision, recall, F1
  2) Sınıf bazında en iyi eşikler ve birlikte verdikleri sonuç
  3) Teşhis: her sınıfın gerçek levhaları için model ne dedi (doğru / sınıf 0 / başka sınıf / aday yok)
  Dosyalar: <sonuç klasörü>/pr_curve.csv, pr_curve.json (ve matplotlib varsa pr_curve.png)
  4) (--gallery N) Gözle kontrol için iki resim:
       gallery_fp.jpg      en yüksek güvenli N yanlış alarm (--gallery-thr üstü), çevresiyle
       gallery_<sınıf>.jpg  --gallery-class sınıfının gerçek levhaları ve modelin dediği

Kullanım (repo kökünden):
  python -m src.evaluation.pr_curve rf_hog-hsv2_neg-detect_detect_val
  python -m src.evaluation.pr_curve negbal_log --gallery 40 --gallery-class 5
"""
import argparse
import sys
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

from src.evaluation.detection_metrics import NMS_CONTAIN, NMS_IOU, iou, match_boxes, nms, precision_recall_f1
from src.machine_learning.base_classifier import SINIF_ADLARI
from src.feature_extraction.preprocess import read_image, write_image

RESULTS_DIR = Path("experiments/results/pipeline")
RAW_DIR = Path("data/raw")
CLASSES = [1, 2, 3, 4, 5]
THRESHOLDS = [round(0.05 * i, 2) for i in range(20)]     # 0.00, 0.05, ..., 0.95


def load_frames(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def short_side(b):
    return min(b[2] - b[0], b[3] - b[1])

NMS = (NMS_IOU, NMS_CONTAIN)     # main() --nms-iou / --nms-contain ile değiştirir
def score(frames, thr, iou_thr, min_side, fp_out=None):
    """thr: sınıf -> eşik. Dönüş: sınıf bazında {"tp", "fp", "fn"} (+ "all").
    fp_out: liste verilirse her yanlış alarm (kare, tahmin) olarak buna eklenir."""


    res = defaultdict(Counter)
    for fr in frames:
        gt = fr["gt"]
        kept = [p for p in fr["preds"] if p[4] != 0 and p[5] >= thr[p[4]]]
        if NMS[0] > 0 and kept:                     # hatla aynı: eşikten SONRA NMS
            kept = [kept[i] for i in nms([p[:4] for p in kept], [p[5] for p in kept], *NMS)]
        _, _, _, matches = match_boxes([g[:4] for g in gt], [p[:4] for p in kept], iou_thr)
        matched_p = set()
        hit = set()
        for i, j, _ in matches:
            matched_p.add(j)
            if gt[i][4] == kept[j][4]:
                hit.add(i)
                res[gt[i][4]]["tp"] += 1
            else:                                   # kutu doğru, sınıf yanlış
                res[kept[j][4]]["fp"] += 1
                if fp_out is not None:
                    fp_out.append((fr, kept[j]))
        for i, g in enumerate(gt):
            if i not in hit:
                res[g[4]]["fn"] += 1
        for j, p in enumerate(kept):
            if j in matched_p or short_side(p) < min_side:
                continue
            if any(iou(p[:4], b) >= iou_thr for b in fr["ignore"]):
                continue
            res[p[4]]["fp"] += 1
            if fp_out is not None:
                fp_out.append((fr, p))
    for c in CLASSES:
        res["all"].update(res[c])
    return res


def prf(c):
    return precision_recall_f1(c["tp"], c["fp"], c["fn"])


def diagnose(frames, iou_thr):
    """Her gerçek levha için en çok örtüşen tahmin: ne dendi, kaç güvenle?"""
    out = defaultdict(lambda: defaultdict(list))   # sınıf -> durum -> [güven]
    for fr in frames:
        for g in fr["gt"]:
            best, best_v = None, iou_thr
            for p in fr["preds"]:
                v = iou(g[:4], p[:4])
                if v >= best_v:
                    best, best_v = p, v
            if best is None:
                out[g[4]]["aday yok"].append(0.0)
            elif best[4] == g[4]:
                out[g[4]]["doğru sınıf"].append(best[5])
            elif best[4] == 0:
                out[g[4]]["sınıf 0 dedi"].append(best[5])
            else:
                out[g[4]][f"{SINIF_ADLARI[best[4]]} dedi"].append(best[5])
    return out

def tile(fr, box, text, raw_dir, size=128, margin=1.0, color=(0, 0, 255)):
    """Kutuyu çevresiyle (her yandan kutu boyunun `margin` katı) keser, kutuyu çizer,
    altına yazıyı ekler. Çevre önemli: kutunun içi tek başına ne olduğunu anlatmayabilir."""
    img = read_image(Path(raw_dir) / fr["session"] / "rgb" / f"{fr['frame']}.jpg")
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, box[:4])
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    cx1, cy1, cx2, cy2 = max(0, x1 - mx), max(0, y1 - my), min(w, x2 + mx), min(h, y2 + my)
    crop = img[cy1:cy2, cx1:cx2].copy()
    cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), color, 1)
    s = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
    out = np.zeros((size + 16, size, 3), np.uint8)
    out[:crop.shape[0], :crop.shape[1]] = crop
    text = text.encode("ascii", "ignore").decode()    # cv2.putText Türkçe harf çizemez
    cv2.putText(out, text, (2, size + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1,
                cv2.LINE_AA)
    return out


def grid(tiles, cols=8):
    if not tiles:
        return None
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def galleries(frames, run_dir, n, thr, cls, iou_thr, min_side, raw_dir):
    """gallery_fp.jpg ve gallery_<sınıf>.jpg dosyalarını yazar."""
    fps = []
    score(frames, {c: thr for c in CLASSES}, iou_thr, min_side, fp_out=fps)
    fps.sort(key=lambda x: -x[1][5])                # en emin yanlış alarmlar önce
    tiles = [tile(fr, p, f"{SINIF_ADLARI[p[4]]} {p[5]:.2f}", raw_dir) for fr, p in fps[:n]]
    g = grid(tiles)
    if g is not None:
        write_image(run_dir / "gallery_fp.jpg", g)
        print(f"Galeri: {run_dir / 'gallery_fp.jpg'}  ({len(tiles)}/{len(fps)} yanlış alarm, eşik {thr})")

    if cls:
        tiles = []
        for fr in frames:
            for gt in fr["gt"]:
                if gt[4] != cls:
                    continue
                best = max(fr["preds"], key=lambda p: iou(gt[:4], p[:4]), default=None)
                if best is None or iou(gt[:4], best[:4]) < iou_thr:
                    text, color = "aday yok", (0, 0, 255)
                else:
                    name = "levha degil" if best[4] == 0 else SINIF_ADLARI[best[4]]
                    text = f"{name} {best[5]:.2f}"
                    color = (0, 200, 0) if best[4] == cls else (0, 0, 255)
                tiles.append(tile(fr, gt, text, raw_dir, color=color))
        g = grid(tiles[:n])
        if g is not None:
            name = SINIF_ADLARI[cls].encode("ascii", "ignore").decode().replace(" ", "_")
            write_image(run_dir / f"gallery_{name}.jpg", g)
            print(f"Galeri: {run_dir / f'gallery_{name}.jpg'}  ({min(n, len(tiles))} levha; "
                  "yeşil = doğru, kırmızı = yanlış/kaçırılan)")

            
def main(argv=None):
    p = argparse.ArgumentParser(description="Güven eşiği analizi (preds.jsonl)")
    p.add_argument("run", help="pipeline sonuç klasörünün adı (tag) ya da yolu")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--gallery", type=int, default=0, help="galeri resimlerinde en fazla kaç kesit (0 = yok)")
    p.add_argument("--gallery-thr", type=float, default=0.5, help="galerideki yanlış alarmlar için eşik")
    p.add_argument("--gallery-class", type=int, default=None,
                   help="gerçek levhaları galeride gösterilecek sınıf (1 dur ... 5 kasis)")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--nms-iou", type=float, default=NMS_IOU, help="0 = NMS kapalı (pipeline ile aynı tut)")
    p.add_argument("--nms-contain", type=float, default=NMS_CONTAIN)
    args = p.parse_args(argv)
    global NMS
    NMS = (args.nms_iou, args.nms_contain)
    run_dir = Path(args.run) if Path(args.run).exists() else RESULTS_DIR / args.run
    frames = load_frames(run_dir / "preds.jsonl")
    n_gt = Counter(g[4] for fr in frames for g in fr["gt"])
    print(f"{run_dir.name}: {len(frames)} kare, {sum(n_gt.values())} levha görünümü "
          f"({', '.join(f'{SINIF_ADLARI[c]} {n_gt[c]}' for c in CLASSES)})\n")

    # 1) Tek eşik
    rows = []
    print(f"{'eşik':>5s}{'TP':>6s}{'FP':>6s}{'FN':>6s}{'prec':>8s}{'recall':>8s}{'F1':>8s}")
    for t in THRESHOLDS:
        r = score(frames, {c: t for c in CLASSES}, args.iou, args.min_side)["all"]
        pr, rc, f1 = prf(r)
        rows.append({"threshold": t, "tp": r["tp"], "fp": r["fp"], "fn": r["fn"],
                     "precision": pr, "recall": rc, "f1": f1})
    best = max(rows, key=lambda x: x["f1"])
    for x in rows:
        mark = "  ← en iyi F1" if x is best else ""
        print(f"{x['threshold']:5.2f}{x['tp']:6d}{x['fp']:6d}{x['fn']:6d}"
              f"{x['precision']:8.3f}{x['recall']:8.3f}{x['f1']:8.3f}{mark}")

    # 2) Sınıf bazında eşik: her sınıfın eşiği kendi F1'ine göre seçilir
    per_class = {}
    print(f"\n{'sınıf':14s}{'en iyi eşik':>12s}{'TP':>5s}{'FP':>5s}{'FN':>5s}{'F1':>7s}")
    for c in CLASSES:
        cand = []
        for t in THRESHOLDS:
            r = score(frames, {k: (t if k == c else 1.01) for k in CLASSES}, args.iou, args.min_side)[c]
            cand.append((prf(r)[2], -r["fp"], -t, t, r))
        # En yüksek F1; eşitse en az yanlış alarm; o da eşitse düşük eşik (daha çok recall)
        f1, _, _, t, r = max(cand, key=lambda x: x[:3])
        per_class[c] = t
        print(f"{SINIF_ADLARI[c][:13]:14s}{t:12.2f}{r['tp']:5d}{r['fp']:5d}{r['fn']:5d}{f1:7.3f}")
    r = score(frames, per_class, args.iou, args.min_side)["all"]
    pr, rc, f1 = prf(r)
    print(f"{'BİRLİKTE':14s}{'':12s}{r['tp']:5d}{r['fp']:5d}{r['fn']:5d}{f1:7.3f}"
          f"   (precision {pr:.3f}, recall {rc:.3f})")

    # 3) Teşhis
    print("\nTeşhis: gerçek levhalarda model ne dedi? (adet · medyan güven)")
    diag = diagnose(frames, args.iou)
    for c in CLASSES:
        parts = [f"{k}: {len(v)} · {statistics.median(v):.2f}" for k, v in
                 sorted(diag[c].items(), key=lambda kv: -len(kv[1]))]
        print(f"  {SINIF_ADLARI[c][:13]:14s}" + "   ".join(parts))

    # Kayıt
    with open(run_dir / "pr_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (run_dir / "pr_curve.json").write_text(json.dumps({
        "best_single": best, "per_class_thresholds": per_class,
        "per_class_result": {"precision": pr, "recall": rc, "f1": f1},
        "diagnosis": {SINIF_ADLARI[c]: {k: len(v) for k, v in diag[c].items()} for c in CLASSES},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot([x["recall"] for x in rows], [x["precision"] for x in rows], marker="o", ms=3)
        for x in rows[::4]:
            ax.annotate(f"{x['threshold']:.2f}", (x["recall"], x["precision"]), fontsize=7)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title(run_dir.name, fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(run_dir / "pr_curve.png", dpi=120)
        print(f"\nGrafik: {run_dir / 'pr_curve.png'}")
    except ImportError:
        print("\n(matplotlib yok: grafik çizilmedi, pr_curve.csv yazıldı)")
    print(f"Kaydedildi: {run_dir / 'pr_curve.csv'}, pr_curve.json")
    if args.gallery:
        galleries(frames, run_dir, args.gallery, args.gallery_thr, args.gallery_class,
                  args.iou, args.min_side, args.raw)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()