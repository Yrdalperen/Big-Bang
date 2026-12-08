"""experiments/configs/image_processing.json içindeki değerlerin seçildiği ölçümler.
Gerekçeler ve sonuç tabloları: experiments/configs/image_processing_rationale.md

Her bölüm, gerekçeler dosyasındaki bir tabloyu üretir.
Sadece AYAR levhaları ölçülür: ortak ayrımın (experiments/configs/split_v1.json) train + val
levhaları. Test levhalarına bakılmaz.

Ölçüt, "bulunabilir": maske ya da aday yöntemi BÜTÜN KAREYE uygulanır, çıkan bölgelerin
sınır kutuları alınır. Kutulardan biri levhanın etiket kutusuyla IoU >= 0,5 veriyorsa levha
"bulunabilir" sayılır. Etiketler sadece bu kontrolde kullanılır.

Kullanım (repo kökünden):
  .venv\\Scripts\\python.exe experiments/scripts/measure_image_processing.py <bölüm> [--step N]

Bölümler:
  compare_colors tartışmalı renk seçenekleri yan yana (kaçan + karede aday), --set ile her havada
  red_sv         kırmızı maske, S ve V eşikleri          [isteğe bağlı: --s 30,40 ile S listesi]
  red_h          kırmızı maske, H sınırları
  blue           mavi maske, S/V (iki birleştirme yöntemi) ve H
  morphology     açma/kapama seçenekleri (kırmızı + mavi)
  corners        köşe sayısı (approxPolyDP) ön bakışı
  hiz30_gray     30 levhası, gri maske ayarı
  hiz30_edge     30 levhası, kenar (Canny) ayarı
  hiz30_mser     30 levhası, MSER ayarı                  (gerekçelerde --step 2)
  hiz30_union    30 levhası, üç yöntemin birleşimi

--set AD: veri seti (varsayılan ClearNoon_b0 = Temel set). Ör. ClearSunset_b0, ClearNoon_b0.45.
--step N: her oturumda her N. kareyi kullanır (varsayılan 1 = hepsi). Yavaş bölümleri kısaltmak için.

Tablolardaki sütunlar:
  buyuk / kucuk : levhanın kısa kenarı >= 30 piksel ise büyük, değilse küçük
  TÜMÜ          : bütün levha görünmelerinde bulunabilir oranı
  birleşme      : en iyi bölge levhadan büyük ama IoU < 0,5 (levha çevresiyle birleşmiş)
  kayıp         : en iyi bölge levhadan küçük ve IoU < 0,5 (levha parçalanmış ya da maskeye girmemiş)
  karede aday   : kare başına ortalama aday sayısı (kısa kenarı >= 8 piksel olanlar)
  Mavi ve köşe tablolarında birleşme/kayıp sütunu yoktur. Morfoloji tablosunda bu sütundaki
  yaya geçidi levhaları her zaman "kayıp" sayılır (orada parça alanına bakılmaz).

Gerekli: data/raw altında Temel set (ClearNoon b0) oturumları, opencv-python, numpy.
Görüntüler src/feature_extraction/preprocess.read_image ile okunur (Türkçe karakterli yollar için).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.feature_extraction.preprocess import read_image  # noqa: E402

RAW_DIR = ROOT / "data" / "raw"
SPLIT_FILE = ROOT / "experiments" / "configs" / "split_v1.json"
# Ayar levhaları = train + val (test sadece en sonda, bir kez kullanılır)
TRAIN_KEYS = {key for key, part in json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["keys"].items()
              if part in ("train", "val")}

RED_CLASSES = ("dur", "yol_ver", "kasis")
DATA_SET = "ClearNoon_b0"  # --set ile değiştirilir (ör. ClearSunset_b0, ClearNoon_b0.45)


# ---------------------------------------------------------------- ortak yardımcılar

def iou(a, b):
    """İki kutunun kesişim / birleşim oranı. Kutu: [x1, y1, x2, y2]."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def frames(classes, step=1):
    """Temel setteki kareleri, içlerindeki istenen sınıflardan AYAR levhalarıyla birlikte verir."""
    for session in sorted(RAW_DIR.glob(f"*_{DATA_SET}_*")):
        for label_file in sorted((session / "labels").glob("*.json"))[::step]:
            signs = [s for s in json.loads(label_file.read_text(encoding="utf-8"))["signs"]
                     if s["name"] in classes and s["key"] in TRAIN_KEYS]
            if signs:
                yield read_image(session / "rgb" / f"{label_file.stem}.jpg", cv2.IMREAD_COLOR), signs


def size_class(box):
    return "kucuk" if min(box[2] - box[0], box[3] - box[1]) < 30 else "buyuk"


def component_boxes(mask):
    """Maskedeki bağlantılı bileşenlerin (8-komşuluk) sınır kutuları."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [[x, y, x + w, y + h] for x, y, w, h, _ in stats[1:]]


def best_match(boxes, target):
    """En yüksek IoU'yu veren kutunun (IoU, alan) değeri."""
    best, area = 0.0, 0
    for b in boxes:
        d = iou(b, target)
        if d > best:
            best, area = d, (b[2] - b[0]) * (b[3] - b[1])
    return best, area


def merge_by_label(boxes, target):
    """ÜST SINIR ölçümü: etiket kutusuna değen bütün parçaları birleştirir.
    Tespit bunu yapamaz (gerçek karede etiket yok); 'gruplama kusursuz olsaydı' durumunu gösterir."""
    touching = [b for b in boxes
                if min(b[2], target[2]) > max(b[0], target[0]) and min(b[3], target[3]) > max(b[1], target[1])]
    if not touching:
        return 0.0
    return iou([min(b[0] for b in touching), min(b[1] for b in touching),
                max(b[2] for b in touching), max(b[3] for b in touching)], target)


def group_boxes(boxes, alpha):
    """ETİKETSİZ yakınlık gruplaması: iki kutu arasındaki yatay ve dikey boşluk, ikisinden büyük
    olanın yüksekliğinin alpha katından küçükse aynı gruba girer (zincirleme). Her grup bir aday."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = boxes[i]
        for j in range(i + 1, n):
            b = boxes[j]
            h = max(a[3] - a[1], b[3] - b[1])
            dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
            if dx <= alpha * h and dy <= alpha * h:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(boxes[i])
    return [[min(b[0] for b in g), min(b[1] for b in g), max(b[2] for b in g), max(b[3] for b in g)]
            for g in groups.values()]


def red_mask(hsv, s, v, h_low=9, h_high=170):
    h = hsv[..., 0]
    return (((h <= h_low) | (h >= h_high)) & (hsv[..., 1] >= s) & (hsv[..., 2] >= v)).astype(np.uint8)


def blue_mask(hsv, s, v, h_low=100, h_high=129):
    h = hsv[..., 0]
    return ((h >= h_low) & (h <= h_high) & (hsv[..., 1] >= s) & (hsv[..., 2] >= v)).astype(np.uint8)


def count(results, key, d, area, target):
    """results[key] = [bulunan, birleşme, kayıp, toplam]"""
    x = results.setdefault(key, [0, 0, 0, 0])
    x[3] += 1
    if d >= 0.5:
        x[0] += 1
    elif area > (target[2] - target[0]) * (target[3] - target[1]):
        x[1] += 1
    else:
        x[2] += 1


def table(title, options, results, groups, show_merge_loss=True):
    """show_merge_loss=False: bu ayrımın anlamlı olmadığı tablolarda o sütunu yazmaz."""
    headers = [f"{s} {b}" for s, b in groups]
    print(f"=== {title} (sadece AYAR levhaları, bütün kare) ===")
    print(f"{'seçenek':<22}| " + " | ".join(f"{h:>13}" for h in headers) + " |   TÜMÜ"
          + (" | birleşme/kayıp" if show_merge_loss else ""))
    for opt in options:
        cells, found, total, merged, lost = [], 0, 0, 0, 0
        for s, b in groups:
            x = results.get((opt, s, b), [0, 0, 0, 0])
            cells.append(f"{'%' + format(100 * x[0] / max(x[3], 1), '.0f'):>13}")
            found += x[0]; total += x[3]; merged += x[1]; lost += x[2]
        print(f"{str(opt):<22}| " + " | ".join(cells) + f" | %{100 * found / max(total, 1):5.1f}"
              + (f" | {merged}/{lost}" if show_merge_loss else ""))
    print()


# ---------------------------------------------------------------- 30 levhası aday yöntemleri

def edge_candidates(gray, blur, canny_low, canny_high, close):
    g = cv2.GaussianBlur(gray, (blur, blur), 0) if blur else gray
    e = cv2.Canny(g, canny_low, canny_high)
    if close:
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close, close)))
    contours, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [[x, y, x + w, y + h] for x, y, w, h in map(cv2.boundingRect, contours)]


def gray_candidates(hsv, s_max, v_min):
    return component_boxes(((hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)).astype(np.uint8))


def mser_candidates(mser, gray):
    return [[x, y, x + w, y + h] for x, y, w, h in mser.detectRegions(gray)[1]]


def count_candidates(boxes):
    return sum(1 for b in boxes if min(b[2] - b[0], b[3] - b[1]) >= 8)


def hiz30_sweep(section, step):
    if section == "hiz30_edge":
        options = [(b, lo, hi, c) for b in (3, 5) for lo, hi in ((30, 90), (50, 150), (80, 200), (100, 250)) for c in (0, 3)]
        header = "blur canny_low canny_high close"
    elif section == "hiz30_gray":
        options = [(s, v) for s in (20, 30, 40, 50) for v in (80, 100, 120, 140)]
        header = "s_max v_min"
    else:
        options = [(d, mn) for d in (3, 5, 8) for mn in (30, 60)]
        header = "delta min_area"
        msers = {p: cv2.MSER_create(delta=p[0], min_area=p[1], max_area=50000) for p in options}
    found = {p: [0, 0] for p in options}
    candidates = {p: 0 for p in options}
    n_frames = 0
    for img, signs in frames(("hiz_30",), step):
        n_frames += 1
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for p in options:
            if section == "hiz30_edge":
                boxes = edge_candidates(gray, *p)
            elif section == "hiz30_gray":
                boxes = gray_candidates(hsv, *p)
            else:
                boxes = mser_candidates(msers[p], gray)
            candidates[p] += count_candidates(boxes)
            for s in signs:
                found[p][0] += 1
                found[p][1] += any(iou(b, s["box"]) >= 0.5 for b in boxes)
    print(f"=== 30 levhası - {section} (AYAR levhaları, {n_frames} kare, her {step}. kare) ===")
    print(f"{header:<32} | bulunabilir | karede aday")
    for p in options:
        print(f"{str(p):<32} | %{100 * found[p][1] / found[p][0]:5.1f}      | {candidates[p] / n_frames:8.0f}")
    print()


def hiz30_union(step):
    # (kenar: blur, canny_low, canny_high, close), MSER delta, (gri: s_max, v_min)
    param_sets = {
        "ayarsız   : kenar(5,50,150,3) mser(d5) gri(S<=40,V>=100)": ((5, 50, 150, 3), 5, (40, 100)),
        "2. seçenek: kenar(3,50,150,3) mser(d5) gri(S<=20,V>=100)": ((3, 50, 150, 3), 5, (20, 100)),
        "SEÇİLEN   : kenar(3,50,150,3) mser(d3) gri(S<=20,V>=100)": ((3, 50, 150, 3), 3, (20, 100)),
        "alternatif: kenar(3,50,150,3) mser(d5) gri(S<=30,V>=120)": ((3, 50, 150, 3), 5, (30, 120)),
    }
    msers = {d: cv2.MSER_create(delta=d, min_area=60, max_area=50000) for d in (3, 5)}
    results = {k: {"buyuk": [0, 0], "kucuk": [0, 0]} for k in param_sets}
    candidates = {k: 0 for k in param_sets}
    n_frames = 0
    for img, signs in frames(("hiz_30",), step):
        n_frames += 1
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mser_boxes = {d: mser_candidates(msers[d], gray) for d in (3, 5)}
        for name, (edge_p, delta, gray_p) in param_sets.items():
            boxes = edge_candidates(gray, *edge_p) + mser_boxes[delta] + gray_candidates(hsv, *gray_p)
            candidates[name] += count_candidates(boxes)
            for s in signs:
                b = size_class(s["box"])
                results[name][b][0] += 1
                results[name][b][1] += any(iou(x, s["box"]) >= 0.5 for x in boxes)
    print(f"=== 30 levhası - üç yöntemin birleşimi (AYAR levhaları, {n_frames} kare, her {step}. kare) ===")
    print(f"{'ayar seti':<58}| büyük | küçük | TÜMÜ   | karede aday")
    for name in param_sets:
        b, k = results[name]["buyuk"], results[name]["kucuk"]
        print(f"{name:<58}| %{100 * b[1] / b[0]:4.0f} | %{100 * k[1] / k[0]:4.0f} | %{100 * (b[1] + k[1]) / (b[0] + k[0]):5.1f} | {candidates[name] / n_frames:7.0f}")
    print()


# ---------------------------------------------------------------- bölümler

def compare_colors():
    """Tartışmalı renk seçeneklerini yan yana ölçer: kaçan görünme sayısı + karede aday sayısı.
    Hava koşullarını karşılaştırmak için --set ile farklı setlerde çalıştırılır."""
    red_opts = [("S40 V80 H<=9|>=170", 40, 80, 9, 170), ("S50 V80 H<=9|>=170", 50, 80, 9, 170),
                ("S40 V80 H<=6|>=170", 40, 80, 6, 170)]
    blue_opts = [("H 100-129", 100, 129), ("H 100-135", 100, 135)]
    found = {o[0]: [0, 0] for o in red_opts + blue_opts}
    cand = {o[0]: 0 for o in red_opts + blue_opts}
    n_red = n_blue = 0
    for img, signs in frames(RED_CLASSES + ("yaya_gecidi",)):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        reds = [x for x in signs if x["name"] in RED_CLASSES]
        blues = [x for x in signs if x["name"] == "yaya_gecidi"]
        if reds:
            n_red += 1
            for name, s, v, a, b in red_opts:
                boxes = component_boxes(red_mask(hsv, s, v, a, b))
                cand[name] += count_candidates(boxes)
                for x in reds:
                    found[name][0] += 1
                    found[name][1] += best_match(boxes, x["box"])[0] >= 0.5
        if blues:
            n_blue += 1
            for name, a, b in blue_opts:
                boxes = component_boxes(blue_mask(hsv, 40, 80, a, b))
                groups = group_boxes([g for g in boxes if (g[2] - g[0]) * (g[3] - g[1]) >= 6], alpha=0.5)
                cand[name] += count_candidates(groups)
                for x in blues:
                    found[name][0] += 1
                    found[name][1] += max([iou(g, x["box"]) for g in groups] + [0]) >= 0.5
    print(f"=== Renk seçenekleri - set {DATA_SET} (AYAR levhaları; kırmızılı {n_red} kare, mavili {n_blue} kare) ===")
    print(f"{'seçenek':<22}| görünme | bulunan | kaçan | bulunabilir | karede aday")
    for o in red_opts + blue_opts:
        t, f = found[o[0]]
        nf = n_red if o in red_opts else n_blue
        print(f"{o[0]:<22}| {t:7d} | {f:7d} | {t - f:5d} | %{100 * f / max(t, 1):5.1f}      | {cand[o[0]] / max(nf, 1):8.1f}")
    print()


RED_GROUPS = [(c, b) for c in RED_CLASSES for b in ("buyuk", "kucuk")]
YAYA_GROUPS = [("yaya", "buyuk"), ("yaya", "kucuk")]


def red_sv(s_values):
    options = [(s, v) for s in s_values for v in (40, 60, 80, 100, 120)]
    results = {}
    for img, signs in frames(RED_CLASSES):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for s, v in options:
            boxes = component_boxes(red_mask(hsv, s, v))
            for x in signs:
                d, area = best_match(boxes, x["box"])
                count(results, ((s, v), x["name"], size_class(x["box"])), d, area, x["box"])
    table("Kırmızı maske - (S_min, V_min), H<=9 veya H>=170", options, results, RED_GROUPS)


def red_h():
    options = [(a, b) for a in (6, 9, 12) for b in (165, 170, 174)]
    results = {}
    for img, signs in frames(RED_CLASSES):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for a, b in options:
            boxes = component_boxes(red_mask(hsv, 40, 80, a, b))
            for x in signs:
                d, area = best_match(boxes, x["box"])
                count(results, ((a, b), x["name"], size_class(x["box"])), d, area, x["box"])
    table("Kırmızı maske - (H<=a, H>=b), S>=40 V>=80", options, results, RED_GROUPS)


def blue():
    options = [(s, v) for s in (30, 40, 50, 60, 80) for v in (60, 80)]
    h_options = [(100, 124), (100, 129), (100, 135), (95, 129), (95, 135)]
    with_label, without_label = {}, {}
    for img, signs in frames(("yaya_gecidi",)):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for s, v in options:
            boxes = component_boxes(blue_mask(hsv, s, v))
            groups = group_boxes([b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= 6], alpha=0.5)
            for x in signs:
                count(with_label, ((s, v), "yaya", size_class(x["box"])), merge_by_label(boxes, x["box"]), 0, x["box"])
                d = max([iou(g, x["box"]) for g in groups] + [0])
                count(without_label, ((s, v), "yaya", size_class(x["box"])), d, 0, x["box"])
        for a, b in h_options:
            boxes = component_boxes(blue_mask(hsv, 40, 80, a, b))
            groups = group_boxes([g for g in boxes if (g[2] - g[0]) * (g[3] - g[1]) >= 6], alpha=0.5)
            for x in signs:
                count(with_label, ((a, b), "yaya", size_class(x["box"])), merge_by_label(boxes, x["box"]), 0, x["box"])
                d = max([iou(g, x["box"]) for g in groups] + [0])
                count(without_label, ((a, b), "yaya", size_class(x["box"])), d, 0, x["box"])
    table("Mavi maske - (S_min, V_min), parçalar ETİKETLE birleştirilmiş (üst sınır)", options, with_label, YAYA_GROUPS, show_merge_loss=False)
    table("Mavi maske - (S_min, V_min), parçalar ETİKETSİZ gruplanmış (alfa=0,5)", options, without_label, YAYA_GROUPS, show_merge_loss=False)
    table("Mavi maske - (H alt, H üst), S>=40 V>=80, etiketle birleştirilmiş (üst sınır)", h_options, with_label, YAYA_GROUPS, show_merge_loss=False)
    table("Mavi maske - (H alt, H üst), S>=40 V>=80, ETİKETSİZ gruplanmış (alfa=0,5)", h_options, without_label, YAYA_GROUPS, show_merge_loss=False)


def morphology():
    ellipse = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    options = {"yok": [], "acma3": [("open", 3)], "kapama3": [("close", 3)],
               "acma3+kapama3": [("open", 3), ("close", 3)], "acma5": [("open", 5)], "kapama5": [("close", 5)]}

    def apply(m, name):
        for op, n in options[name]:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN if op == "open" else cv2.MORPH_CLOSE, ellipse(n))
        return m

    results = {}
    for img, signs in frames(RED_CLASSES + ("yaya_gecidi",)):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mr, mb = red_mask(hsv, 40, 80), blue_mask(hsv, 40, 80)
        for name in options:
            boxes_r, boxes_b = component_boxes(apply(mr, name)), component_boxes(apply(mb, name))
            for x in signs:
                if x["name"] == "yaya_gecidi":
                    count(results, (name, "yaya", size_class(x["box"])), merge_by_label(boxes_b, x["box"]), 0, x["box"])
                else:
                    d, area = best_match(boxes_r, x["box"])
                    count(results, (name, "kirmizi", size_class(x["box"])), d, area, x["box"])
    table("Morfoloji (elips çekirdek), kırmızı + mavi", list(options), results,
          [("kirmizi", "buyuk"), ("kirmizi", "kucuk"), ("yaya", "buyuk"), ("yaya", "kucuk")])


def corners():
    """Kırmızı maskede en iyi lekenin dış konturu -> approxPolyDP -> köşe sayısı.
    Doğru sayılan: Dur 7-9 köşe, Yol Ver ve Kasis 3 köşe. Hücre: tüm levhalar içinde doğru oranı."""
    options = {"yok": 0, "kapama3": 3, "kapama5": 5}
    results = {}
    for img, signs in frames(RED_CLASSES):
        m0 = red_mask(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), 40, 80)
        for name, n in options.items():
            m = m0 if n == 0 else cv2.morphologyEx(m0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
            n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for x in signs:
                box = x["box"]
                best, idx = 0.0, -1
                for i in range(1, n_comp):
                    xx, yy, ww, hh, _ = stats[i]
                    d = iou([xx, yy, xx + ww, yy + hh], box)
                    if d > best:
                        best, idx = d, i
                for eps in (0.02, 0.04):
                    q = results.setdefault(((name, eps), x["name"], size_class(box)), [0, 0, 0, 0])
                    q[3] += 1
                    if best >= 0.5:
                        xx, yy, ww, hh, _ = stats[idx]
                        contours, _ = cv2.findContours((labels[yy:yy + hh, xx:xx + ww] == idx).astype(np.uint8),
                                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        c = max(contours, key=cv2.contourArea)
                        n_corners = len(cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True))
                        q[0] += (7 <= n_corners <= 9) if x["name"] == "dur" else (n_corners == 3)
    table("Köşe sayısı doğru oranı - (kapama, epsilon)", [(a, e) for e in (0.02, 0.04) for a in options],
          results, RED_GROUPS, show_merge_loss=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Görüntü işleme parametre ölçümleri (sadece AYAR levhaları)")
    p.add_argument("section", choices=["compare_colors", "red_sv", "red_h", "blue", "morphology", "corners",
                                       "hiz30_gray", "hiz30_edge", "hiz30_mser", "hiz30_union"])
    p.add_argument("--step", type=int, default=1, help="her N. kareyi kullan (varsayılan 1)")
    p.add_argument("--s", default="30,40,50,60", help="red_sv için S listesi, ör. 30,40")
    p.add_argument("--set", default="ClearNoon_b0", help="veri seti, ör. ClearSunset_b0, CloudyNoon_b0, ClearNoon_b0.45")
    a = p.parse_args()
    DATA_SET = a.set
    if a.section == "compare_colors":
        compare_colors()
    elif a.section == "red_sv":
        red_sv(tuple(int(q) for q in a.s.split(",")))
    elif a.section == "red_h":
        red_h()
    elif a.section == "blue":
        blue()
    elif a.section == "morphology":
        morphology()
    elif a.section == "corners":
        corners()
    elif a.section == "hiz30_union":
        hiz30_union(a.step)
    else:
        hiz30_sweep(a.section, a.step)
