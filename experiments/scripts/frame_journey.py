"""
Bir karenin yolculuğu (sunum görseli)

Tek bir kareyi hattın her aşamasından sonra çizip ayrı resimler olarak kaydeder:
  1_ham            : kameradan gelen kare
  2_adaylar        : tespitin ürettiği bütün adaylar (sarı)
  3_kapi           : kapıdan geçen adaylar (camgöbeği)
  4_siniflandirma  : RF'nin her adaya verdiği karar (gri = elendi: "levha değil" ya da düşük güven)
  5_sonuc          : eşik + NMS sonrası nihai levhalar

Aşamalar burada tek tek yeniden kuruluyor; sonunda aynı kare run_frame()'e de verilip
sonuçların birebir aynı olduğu kontrol ediliyor (görsel gerçek hattı gösteriyor mu?).

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m experiments.scripts.frame_journey --session Town15_ClearNoon_b0_20261204_205751 --frame 221099
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.detection_metrics import NMS_CONTAIN, NMS_IOU, nms
from src.evaluation.eval_detection import load_detector, short_side
from src.feature_extraction.preprocess import crop, read_image, write_image
from src.integration.pipeline import COLORS, RAW_DIR, load_model, run_frame
from src.machine_learning.train_experiment import extract_features

OUT_DIR = Path("experiments/results/journey")
# cv2.putText Türkçe harf çizemez, etiketleri ASCII yazıyoruz
ETIKET = {0: "-", 1: "DUR", 2: "YOL VER", 3: "30", 4: "YAYA GECIDI", 5: "KASIS"}
SARI, CAMGOBEGI, GRI = (0, 220, 255), (255, 200, 0), (150, 150, 150)   # BGR


def kutular(img, boxes, color, thick):
    """Kutuları tek renkle çizer (etiketsiz)."""
    out = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
    return out


def etiketli(img, preds, min_conf):
    """Tahminleri sınıf adı + güvenle çizer. Elenecek olanlar (sınıf 0 ya da düşük güven) gri."""
    out = img.copy()
    for p in preds:
        ok = p["cls"] != 0 and p["conf"] >= min_conf
        col = COLORS[p["cls"]] if ok else GRI
        x1, y1, x2, y2 = map(int, p["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 3 if ok else 2)
        cv2.putText(out, f"{ETIKET[p['cls']]} {p['conf']:.2f}", (x1, max(18, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Bir karenin hat içindeki yolculuğunu çizer")
    p.add_argument("--session", required=True, help="data/raw altındaki oturum klasörü")
    p.add_argument("--frame", required=True, help="kare numarası, ör. 221099")
    p.add_argument("--model", default="rf_all")
    p.add_argument("--gate", default="rf_gate_all")
    p.add_argument("--gate-tau", type=float, default=0.7)
    p.add_argument("--min-conf", type=float, default=0.55)
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--detector", default="experiments.scripts.detect_variants:beyazlik")
    p.add_argument("--out", default=str(OUT_DIR))
    args = p.parse_args(argv)

    sdir = RAW_DIR / args.session
    img = read_image(sdir / "rgb" / f"{args.frame}.jpg", cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Kare bulunamadı: {sdir}/rgb/{args.frame}.jpg")
    signs = json.loads((sdir / "labels" / f"{args.frame}.json").read_text(encoding="utf-8"))["signs"]
    detect = load_detector(args.detector)
    model, meta = load_model(args.model)
    g_model, g_meta = load_model(args.gate)

    # 1) Aday tespiti: görüntü işlemeyle "levha olabilecek" yerler
    cands = [list(map(float, b)) for b in detect(img, signs)]
    cands = [b for b in cands if short_side(b) >= args.min_side]

    # 2) Kapı: ucuz HSV modeli, "levha değil" güveni τ'yu geçen adayı atar
    boxes, crops = [], []
    for b in cands:
        c = crop(img, b)
        if c is not None:
            boxes.append(b)
            crops.append(c)
    keep = []
    if crops:
        Xg = np.array([extract_features(c, g_meta["features"]) for c in crops])
        i0 = list(g_model.model.classes_).index(0)               # "levha değil" sütunu
        keep = g_model.model.predict_proba(Xg)[:, i0] < args.gate_tau
    kalan = [(b, c) for b, c, k in zip(boxes, crops, keep) if k]

    # 3) Sınıflandırma: HOG + HSV öznitelikleri, RF 300
    preds = []
    if kalan:
        X = np.array([extract_features(c, meta["features"]) for _, c in kalan])
        cls, conf = model.predict_with_confidence(X)
        preds = [{"box": b, "cls": int(k), "conf": float(q)}
                 for (b, _), k, q in zip(kalan, cls, conf)]

    # 4) Güven eşiği + NMS
    final = [q for q in preds if q["cls"] != 0 and q["conf"] >= args.min_conf]
    if final:
        idx = nms([q["box"] for q in final], [q["conf"] for q in final], NMS_IOU, NMS_CONTAIN)
        final = [final[i] for i in idx]

    # Kontrol: gerçek hat aynı kareye aynı sonucu vermeli
    ref, n_ref, _ = run_frame(img, signs, detect, model, meta["features"], args.min_side,
                              args.min_conf, gate=(g_model, g_meta["features"]),
                              gate_tau=args.gate_tau)
    assert n_ref == len(cands) and [q["box"] for q in ref] == [q["box"] for q in final], \
        "Aşamalar hatla tutarsız!"

    out = Path(args.out) / f"{args.session}_{args.frame}"
    out.mkdir(parents=True, exist_ok=True)
    resimler = {
        "1_ham": img,
        "2_adaylar": kutular(img, cands, SARI, 2),
        "3_kapi": kutular(img, [b for b, _ in kalan], CAMGOBEGI, 3),
        "4_siniflandirma": etiketli(img, preds, args.min_conf),
        "5_sonuc": etiketli(img, final, args.min_conf),
    }
    for ad, r in resimler.items():
        write_image(out / f"{ad}.jpg", r)
    print(f"{len(cands)} aday -> kapıdan {len(kalan)} geçti -> {len(final)} levha: "
          + ", ".join(f"{ETIKET[q['cls']]} {q['conf']:.2f}" for q in final))
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()