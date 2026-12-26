"""Aday filtrelerinin ölçümü: adaylar bir kez kaydedilir, filtreler kayıt üzerinde denenir.
Gerekçeler ve sonuç tabloları: experiments/configs/image_processing_rationale.md ("Aday filtreleri").

Filtrelerin kendisi src/image_processing/detect.py içindedir (shape_mask, dedupe_mask). Bu betik
aynı fonksiyonları çağırır: ölçülen şey, canlıda çalışan kodun kendisidir.

Neden kayıt? Her filtre denemesinde 6 seti baştan işlemek ~20 dakika sürer. Adaylar (grup, kutu,
bölge alanı) bir kez kaydedilirse her deneme saniyeler sürer ve bütün denemeler aynı adaylar
üzerinde yapılır.

Kurallar (sızıntı olmasın diye):
  - Kayıp sayımı değerlendirme betiğiyle (src/evaluation/eval_detection.py) aynı kuralla yapılır:
    sadece seçilen parçanın (varsayılan train + val) ve kısa kenarı >= --min-side olan levhalar sayılır,
    eşleştirme src/evaluation/detection_metrics.match_boxes (birebir, IoU >= --match-iou).
  - Karede aday sayısı sadece İÇİNDE TEST LEVHASI OLMAYAN karelerden hesaplanır.
  - Test levhaları hiçbir karara girmez.
  - Eşikler: her bulunan görünümün en yüksek IoU'lu adayını koruyacak aralık, payla genişletilir ve
    dışa doğru yuvarlanır. Önce train'den seçilip val'de kontrol edilir (--stage check), sonra
    train + val'den seçilir (--stage final).

Kayıt: experiments/results/detection/candidate_cache/<Hava>_b<blur>.npz (git'e girmez). Adaylar
kayıt anındaki filters.min_side uygulanmış haldedir.

Kullanım (repo kökünden):
  python -u experiments/scripts/measure_filters.py cache --weather ClearNoon --blur 0
  python experiments/scripts/measure_filters.py labels
  python experiments/scripts/measure_filters.py score
  python experiments/scripts/measure_filters.py stats
  python experiments/scripts/measure_filters.py filters --stage check
  python experiments/scripts/measure_filters.py filters --stage final --write-config
  python experiments/scripts/measure_filters.py position --stage check
  python experiments/scripts/measure_filters.py position --stage final --c <check'te seçilen> --write-config
  python experiments/scripts/measure_filters.py options
  python experiments/scripts/measure_filters.py verify
  python experiments/scripts/measure_filters.py roi --stage check
  python -u experiments/scripts/measure_filters.py --cache-dir <klasör> cache --weather <W> --blur <B> --roi <x_min> <x_max> <y_min> <y_max>
  python experiments/scripts/measure_filters.py --cache-dir <klasör> current
  python experiments/scripts/measure_filters.py speed --set ClearNoon_b0 --step 10 --rois A:0,1,0.216667,1 B:0,1,0.131944,1
  python experiments/scripts/measure_filters.py parts --set ClearNoon_b0 --step 10
  python experiments/scripts/measure_filters.py speed --set ClearNoon_b0 --step 10 --parallel-ab
  python experiments/scripts/measure_filters.py speed --set ClearNoon_b0 --step 10 --msers d5:5,60,50000,1 a100:3,100,50000,1 a200:3,200,50000,1 yarim:3,60,50000,0.5
  python experiments/scripts/measure_filters.py variant-loss --set ClearNoon_b0 --name d5 --mser 5,60,50000,1
  python experiments/scripts/measure_filters.py variant-summary

Gökyüzü kırpma (ROI, 11 Aralık): kesim çizgileri SADECE etiketlerden: üst = min(en üst / 1,2, en üst - 40 px),
alt = max(en alt * 1,2, en alt + 40 px), yanlar aynı mantık; kareyle sınırlı. ROI aday üretimini değiştirebildiği
için adaylar ROI açıkken AYRI bir klasöre yeniden kaydedilir ve kayıp orada, bugünkü filtrelerle ölçülür.

Konum filtresi (position, 11 Aralık): bütün gruplar için TEK bant ve TEK oran eşiği.
  - check: her c değeri için eşikler train levhalarından; c, levha olmayan adayları en çok atan değer
    olarak SADECE val ve test levhası olmayan karelerde seçilir. Seçilen c val'de bir kez kontrol edilir.
  - final: seçilen c ile eşikler train + val'den; 6 sette kayıp 0 değilse JSON'a yazılmaz.
"""
import argparse
import copy
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.evaluation.detection_metrics import match_boxes                 # noqa: E402
from src.evaluation.eval_detection import iter_sessions                  # noqa: E402
from src.feature_extraction.preprocess import read_image                 # noqa: E402
from src.image_processing.config import CONFIG_FILE, load_config         # noqa: E402
from src.image_processing.masks import (blue_candidates, edge_candidates,  # noqa: E402
                                        gray_candidates, mser_candidates, red_candidates)
from src.image_processing.preprocess import prepare, roi_bounds, shift_boxes    # noqa: E402
from src.image_processing.detect import (GROUPS, apply_filters, box_props, dedupe_mask,  # noqa: E402
                                         candidate_jobs, candidate_mask, dedupe_frame, detect,
                                         filter_min_side, generate_candidates, iou_matrix,
                                         position_mask, touches_border)
from src.machine_learning.dataset_index import SPLIT_FILE, load_split    # noqa: E402

RAW_DIR = Path("data/raw")
CACHE_DIR = Path("experiments/results/detection/candidate_cache")
SETS = [("ClearNoon", 0.0), ("ClearNoon", 0.45), ("ClearSunset", 0.0),
        ("CloudyNoon", 0.0), ("HardRainNoon", 0.0), ("WetNoon", 0.0)]
PART_NO = {"train": 0, "val": 1}
RULE = {"min_side": 20, "match_iou": 0.5}   # değerlendirme kuralı; komut satırından değişir


def set_name(weather, blur):
    return f"{weather}_b{blur:g}"


def all_sets():
    return [set_name(w, b) for w, b in SETS]


# ---------------------------------------------------------------- kayıt
def cache(weather, blur, max_sessions=None, roi=None):
    """Bir setin bütün karelerinde adayları üretip kaydeder.
    Satır biçimi: cand[i] = [grup, x1, y1, x2, y2] (int16), area[i] = bölge alanı (float32).
    roi = [x_min, x_max, y_min, y_max] (karenin oranı) verilirse JSON'daki ROI yerine bu kullanılır."""
    cfg = load_config()
    if roi is not None:
        cfg = copy.deepcopy(cfg)
        cfg["preprocess"]["roi"] = dict(zip(("x_min", "x_max", "y_min", "y_max"), roi), enabled=True)
    min_side = cfg["filters"]["min_side"]
    sessions = list(iter_sessions(RAW_DIR, [weather], blur))[:max_sessions]
    frames, start, cand, area = [], [0], [], []
    t0 = time.time()
    for n, (sdir, _) in enumerate(sessions, 1):
        for lf in sorted((sdir / "labels").glob("*.json")):
            img = read_image(sdir / "rgb" / f"{lf.stem}.jpg", cv2.IMREAD_COLOR)
            if img is None:
                print(f"  okunamadı: {sdir.name}/{lf.stem}.jpg", flush=True)
                continue
            groups = generate_candidates(img, cfg)
            for gi, name in enumerate(GROUPS):
                boxes, areas = groups[name]["boxes"], groups[name]["areas"]
                keep = set(map(tuple, filter_min_side(boxes, min_side)))
                for b, a in zip(boxes, areas):
                    if tuple(b) in keep:
                        cand.append([gi, *b])
                        area.append(a)
            frames.append(f"{sdir.name}/{lf.stem}")
            start.append(len(cand))
        print(f"  {n}/{len(sessions)} {sdir.name}  {time.time() - t0:.0f} sn", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{set_name(weather, blur)}.npz"
    np.savez_compressed(out, frames=np.array(frames), start=np.array(start, np.int64),
                        cand=np.array(cand, np.int16).reshape(-1, 5),
                        area=np.array(area, np.float32), min_side=min_side,
                        roi=json.dumps(cfg["preprocess"]["roi"], sort_keys=True))
    print(f"Kaydedildi: {out}  kare {len(frames)}  aday {len(cand)}", flush=True)


# ---------------------------------------------------------------- etiketler
def cache_labels(set_key):
    """Kayıttaki karelerin etiketlerini bir kez okuyup kaydeder (puanlamayı hızlandırmak için).
    gt satırı: [kare sırası, parça (0 train, 1 val, 2 test, 3 ayrımda yok), sınıf no, x1, y1, x2, y2].
    Bütün levhalar yazılır; sayılanlar puanlamada parça ve boyutla ayrılır."""
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    split = load_split(SPLIT_FILE)
    part_no = {"train": 0, "val": 1, "test": 2}
    rows, names = [], {}
    for i, fid in enumerate(d["frames"]):
        sess, stem = str(fid).split("/")
        signs = json.loads((RAW_DIR / sess / "labels" / f"{stem}.json").read_text(encoding="utf-8"))["signs"]
        for g in signs:
            c = names.setdefault(g["name"], len(names))
            rows.append([i, part_no.get(split.get(g["key"]), 3), c, *g["box"]])
    np.savez_compressed(CACHE_DIR / f"{set_key}_labels.npz", gt=np.array(rows, np.float32).reshape(-1, 7),
                        names=np.array(list(names)))
    print(f"  {set_key}: {len(rows)} etiket", flush=True)


def frame_size(set_key):
    """Kare boyutu oturumun meta.json dosyasından (img_w, img_h)."""
    sess = str(np.load(CACHE_DIR / f"{set_key}.npz")["frames"][0]).split("/")[0]
    meta = json.loads((RAW_DIR / sess / "meta.json").read_text(encoding="utf-8"))
    return meta["img_w"], meta["img_h"]


def load_set(set_key):
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    lab = np.load(CACHE_DIR / f"{set_key}_labels.npz")
    gt = lab["gt"]
    by_frame = np.split(gt, np.searchsorted(gt[:, 0], np.arange(1, len(d["frames"]))))
    return d["start"], d["cand"], d["area"], by_frame, list(lab["names"])


def counted(g, parts):
    """Sayılan levhalar: seçilen parçalar ve kısa kenar >= değerlendirme sınırı."""
    ss = np.minimum(g[:, 5] - g[:, 3], g[:, 6] - g[:, 4])
    return np.isin(g[:, 1], parts) & (ss >= RULE["min_side"])


# ---------------------------------------------------------------- puanlama
def score_mask(set_key, keep_fn, parts):
    """keep_fn(start, cand, area) -> maske. Dönüş: bulunan, sayılan, karede ort. aday (temiz kareler), kare.
    Eşleştirme değerlendirme betiğiyle aynı fonksiyon (match_boxes, birebir)."""
    start, cand, area, by_frame, _ = load_set(set_key)
    keep = keep_fn(start, cand, area)
    pn = [PART_NO[p] for p in parts]
    tp = total = 0
    clean = []
    for i, g in enumerate(by_frame):
        s, e = start[i], start[i + 1]
        k = keep[s:e]
        gt = g[counted(g, pn)][:, 3:7].tolist()
        if gt:
            tp += match_boxes(gt, cand[s:e][k, 1:].tolist(), RULE["match_iou"])[0]
            total += len(gt)
        if not (g[:, 1] == 2).any():
            clean.append(int(k.sum()))
    return tp, total, float(np.mean(clean)), len(clean)


# ---------------------------------------------------------------- istatistik (4c)
def collect(set_key, pn):
    """Her bulunan (sayılan) levha görünümü için en yüksek IoU'lu adayın sırası +
    levha olmayan adaylar (temiz karelerde, hiçbir etiketle IoU >= 0,1 vermeyen)."""
    start, cand, area, by_frame, names = load_set(set_key)
    sign_rows, non_idx = [], []
    for i, g in enumerate(by_frame):
        s, e = start[i], start[i + 1]
        if e == s:
            continue
        m = iou_matrix(g[:, 3:7], cand[s:e, 1:]) if len(g) else np.zeros((0, e - s))
        for j in np.where(counted(g, pn))[0]:
            best = int(np.argmax(m[j]))
            if m[j, best] >= RULE["match_iou"]:
                sign_rows.append([s + best, i, int(g[j, 1]), int(g[j, 2]), float(m[j, best])])
        if not (g[:, 1] == 2).any():
            far = (m < 0.1).all(axis=0) if len(g) else np.ones(e - s, bool)
            non_idx.append(np.arange(s, e)[far])
    sign = np.array(sign_rows, np.float64).reshape(-1, 5)
    non = np.concatenate(non_idx) if non_idx else np.zeros(0, int)
    return cand, area, sign, non, names


def stats(set_keys, margin, out_csv):
    """4c: levha adaylarının ölçüleri (train ve val ayrı), aykırılar ve levha olmayanlarla karşılaştırma."""
    allp = {p: {k: [] for k in ("grp", "long", "aspect", "extent", "set", "frame", "cls", "iou")} for p in PART_NO}
    nonp = {k: [] for k in ("grp", "long", "aspect", "extent")}
    for key in set_keys:
        for part in PART_NO:
            cand, area, sign, non, names = collect(key, [PART_NO[part]])
            idx = sign[:, 0].astype(int)
            pr = box_props(cand[idx, 1:], area[idx])
            a = allp[part]
            a["grp"] += cand[idx, 0].tolist(); a["long"] += pr["long"].tolist()
            a["aspect"] += pr["aspect"].tolist(); a["extent"] += pr["extent"].tolist()
            a["set"] += [key] * len(idx); a["frame"] += sign[:, 1].astype(int).tolist()
            a["cls"] += [names[int(c)] for c in sign[:, 3]]; a["iou"] += sign[:, 4].tolist()
            if part == "train":            # levha olmayanlar bir kez yeter (parçadan bağımsız)
                prn = box_props(cand[non, 1:], area[non])
                nonp["grp"] += cand[non, 0].tolist()
                for k in ("long", "aspect", "extent"):
                    nonp[k] += prn[k].tolist()
        print(f"  {key} tamam", flush=True)
    A = {p: {k: np.array(v) for k, v in d.items()} for p, d in allp.items()}
    N = {k: np.array(v) for k, v in nonp.items()}
    q = lambda x: [np.min(x), np.percentile(x, 1), np.median(x), np.percentile(x, 99), np.max(x)] if len(x) else [np.nan] * 5
    print("\nLevhayı yakalayan (en yüksek IoU'lu) adayların ölçüleri: en az / %1 / ortanca / %99 / en çok")
    for gi, gname in enumerate(GROUPS):
        for part in PART_NO:
            sel = A[part]["grp"] == gi
            print(f"  {gname:7s} {part:5s} n={sel.sum():5d}  " + "  ".join(
                f"{k}[" + " ".join(f"{v:.2f}" if k != "long" else f"{v:.0f}" for v in q(A[part][k][sel])) + "]"
                for k in ("long", "aspect", "extent")))
    print(f"\nLevha olmayan adaylar (temiz kareler) ve %{margin * 100:.0f} paylı eşiklerin (train'den) atacağı oran:")
    for gi, gname in enumerate(GROUPS):
        tr = A["train"]["grp"] == gi
        nn = N["grp"] == gi
        if tr.sum() == 0:
            print(f"  {gname}: train'de levha adayı yok"); continue
        lmax = A["train"]["long"][tr].max() * (1 + margin)
        amin = A["train"]["aspect"][tr].min() / (1 + margin)
        amax = A["train"]["aspect"][tr].max() * (1 + margin)
        emin = A["train"]["extent"][tr].min() / (1 + margin)
        L, AS, E = N["long"][nn], N["aspect"][nn], N["extent"][nn]
        r_l = (L > lmax).mean(); r_a = ((AS < amin) | (AS > amax)).mean(); r_e = (E < emin).mean()
        r_all = ((L > lmax) | (AS < amin) | (AS > amax) | (E < emin)).mean()
        va = A["val"]["grp"] == gi
        v_out = ((A["val"]["long"][va] > lmax) | (A["val"]["aspect"][va] < amin) | (A["val"]["aspect"][va] > amax)
                 | (A["val"]["extent"][va] < emin)).sum()
        print(f"  {gname:7s} levha olmayan n={nn.sum():8d}  eşikler: uzun<={lmax:.0f}  en-boy[{amin:.2f},{amax:.2f}]  "
              f"doluluk>={emin:.3f}")
        print(f"          atılan oran: boyut %{r_l * 100:.1f}  en-boy %{r_a * 100:.1f}  doluluk %{r_e * 100:.1f}  "
              f"hepsi %{r_all * 100:.1f}   | val levha adayı eşik dışında: {v_out} / {va.sum()}")
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("part,set,frame,cls,grp,iou,long,aspect,extent\n")
        for part in PART_NO:
            a = A[part]
            for r in zip(a["set"], a["frame"], a["cls"], a["grp"], a["iou"], a["long"], a["aspect"], a["extent"]):
                f.write(f"{part},{r[0]},{r[1]},{r[2]},{GROUPS[int(r[3])]},{r[4]:.3f},{r[5]:.0f},{r[6]:.3f},{r[7]:.3f}\n")
    print(f"\nAyrıntı: {out_csv}")


# ---------------------------------------------------------------- filtreler (4d)
def floor2(x):
    return math.floor(x * 100) / 100


def ceil2(x):
    return math.ceil(x * 100) / 100


def floor3(x):
    return math.floor(x * 1000) / 1000


def thresholds(set_keys, parts, margin, dedupe_iou):
    """Eşikler (JSON'daki filters biçiminde): seçilen parçalardaki her bulunan görünümün en yüksek
    IoU'lu adayını koruyacak aralıklar, payla genişletilmiş ve DIŞA DOĞRU yuvarlanmış.
    En-boy aralığı kareye değmeyen adaylardan seçilir (kenardakiler muaf). 30 grubunda doluluk yok:
    kenar yönteminin açık konturları levhayı yakalasa bile ~0 verir."""
    f0 = load_config()["filters"]
    pn = [PART_NO[p] for p in parts]
    acc = {gi: {"long": [], "aspect": [], "extent": []} for gi in range(len(GROUPS))}
    for key in set_keys:
        w, h = frame_size(key)
        cand, area, sign, _, _ = collect(key, pn)
        idx = sign[:, 0].astype(int)
        pr = box_props(cand[idx, 1:], area[idx])
        inner = ~touches_border(cand[idx, 1:], w, h, f0["border_tol"])
        for gi in range(len(GROUPS)):
            g = cand[idx, 0] == gi
            acc[gi]["long"] += pr["long"][g].tolist()
            acc[gi]["aspect"] += pr["aspect"][g & inner].tolist()
            acc[gi]["extent"] += pr["extent"][g].tolist()
    th = {"min_side": f0["min_side"], "border_tol": f0["border_tol"],
          "max_long": {}, "aspect": {}, "min_extent": {}, "dedupe_iou": dedupe_iou}
    for k in ("cross_group_dedupe", "position"):          # bu aşamada hesaplanmaz, JSON'daki hali korunur
        if k in f0:
            th[k] = f0[k]
    for gi, name in enumerate(GROUPS):
        a = {k: np.array(v) for k, v in acc[gi].items()}
        th["max_long"][name] = int(math.ceil(a["long"].max() * (1 + margin)))
        th["aspect"][name] = [floor2(a["aspect"].min() / (1 + margin)), ceil2(a["aspect"].max() * (1 + margin))]
        th["min_extent"][name] = None if name == "hiz_30" else floor2(a["extent"].min() / (1 + margin))
    return th


def open_filters(th, use):
    """Sadece 'use' içindeki filtreler açık bir eşik kopyası (adım adım tablo için)."""
    f = json.loads(json.dumps(th))
    for name in GROUPS:
        if "size" not in use:
            f["max_long"][name] = 10 ** 9
        if "aspect" not in use:
            f["aspect"][name] = [0.0, 10.0 ** 9]
        if "extent" not in use:
            f["min_extent"][name] = None
    if "position" not in use:
        f["position"] = None
    if "cross" not in use:
        f["cross_group_dedupe"] = False
    return f


def mask_fn(set_key, f, dedupe):
    """Kayıt üzerinde detect.py'deki filtreleri (candidate_mask, dedupe_frame) uygulayan fonksiyon.
    dedupe: tekrar eşiği; None ise tekrar filtresi (grup içi ve gruplar arası) uygulanmaz."""
    img_w, img_h = frame_size(set_key)

    def fn(start, cand, area):
        keep = candidate_mask(cand[:, 0], cand[:, 1:], area, f, img_w, img_h)
        if dedupe is None:
            return keep
        fd = dict(f, dedupe_iou=dedupe)
        out = keep.copy()
        for i in range(len(start) - 1):
            s, e = start[i], start[i + 1]
            if e - s > 1:
                out[s:e] = dedupe_frame(cand[s:e, 0], cand[s:e, 1:], keep[s:e], fd)
        return out
    return fn


def run_filters(set_keys, margin, ious, stage, write_config):
    """stage 'check': eşikler train'den, kayıp val'de. 'final': eşikler ve kayıp train + val."""
    sel_parts, chk_parts = (["train"], ["val"]) if stage == "check" else (["train", "val"], ["train", "val"])
    th = thresholds(set_keys, sel_parts, margin, ious[0])
    print(f"\nAŞAMA {stage}: eşikler {'+'.join(sel_parts)} (pay %{margin * 100:.0f}, dışa yuvarlanmış), "
          f"kayıp {'+'.join(chk_parts)}")
    for name in GROUPS:
        ex = "yok" if th["min_extent"][name] is None else f">= {th['min_extent'][name]}"
        print(f"  {name:7s} uzun <= {th['max_long'][name]}  en-boy {th['aspect'][name]} (kenara değen muaf)  doluluk {ex}")
    # Bu tablo boyut/en-boy/doluluk/grup içi tekrarı ölçer; konum ve gruplar arası tekrar kapalı
    # (onları "position" komutu ölçer).
    steps = [("filtresiz", [], None), ("+boyut", ["size"], None), ("+en-boy", ["size", "aspect"], None),
             ("+doluluk", ["size", "aspect", "extent"], None)] + \
            [(f"+tekrar {t}", ["size", "aspect", "extent"], t) for t in ious]
    base = {}
    print(f"  {'adım':16s} " + " ".join(f"{k[:14]:>22s}" for k in set_keys))
    for label, use, dd in steps:
        f = open_filters(th, use)
        cells = []
        for key in set_keys:
            tp, total, mc, _ = score_mask(key, mask_fn(key, f, dd), chk_parts)
            base.setdefault(key, tp)
            cells.append(f"{tp:4d}/{total} k{base[key] - tp:+d} a{mc:6.0f}")
        print(f"  {label:16s} " + " ".join(f"{c:>22s}" for c in cells), flush=True)
    if write_config:
        write_filters_config(th)
    return th


# ---------------------------------------------------------------- konum (11 Aralık)
def position_data(set_key, f, sign_parts, non_exclude):
    """Mevcut filtrelerden (f: a-e) geçen adaylarda:
    S = sign_parts içindeki her bulunan (sayılan) levhanın en yüksek IoU'lu adayının kutusu,
    N = levha olmayan adaylar (hiçbir etiketle IoU >= 0,1 vermeyen), içinde non_exclude parçalarından
        levha OLMAYAN karelerden."""
    start, cand, area, by_frame, _ = load_set(set_key)
    keep = mask_fn(set_key, f, f["dedupe_iou"])(start, cand, area)
    S, N = [], []
    for i, g in enumerate(by_frame):
        s, e = start[i], start[i + 1]
        idx = np.where(keep[s:e])[0] + s
        if len(idx) == 0:
            continue
        m = iou_matrix(g[:, 3:7], cand[idx, 1:]) if len(g) else np.zeros((0, len(idx)))
        for j in np.where(counted(g, sign_parts))[0]:
            k = int(np.argmax(m[j]))
            if m[j, k] >= RULE["match_iou"]:
                S.append(cand[idx[k], 1:])
        if not np.isin(g[:, 1], non_exclude).any():
            far = (m < 0.1).all(axis=0) if len(g) else np.ones(len(idx), bool)
            N.append(cand[idx[far], 1:])
    S = np.array(S, np.float64).reshape(-1, 4)
    N = np.concatenate(N).astype(np.float64) if N else np.zeros((0, 4))
    return S, N


def position_thresholds(S, c, margin, horizon_y, size):
    """Bütün gruplar için tek bant ve tek oran eşiği: her bulunan levhanın adayını koruyacak aralık,
    payla genişletilmiş ve dışa doğru yuvarlanmış. Bant payı = açıklığın %margin'i (konum kendi
    büyüklüğü olan bir değer değil, y = 0 keyfi); oran alt sınırı = en küçük / (1 + margin)."""
    yc = (S[:, 1] + S[:, 3]) / 2
    long_side = np.maximum(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    span = yc.max() - yc.min()
    with np.errstate(divide="ignore"):                 # c = 0 ve tam ufuktaki levha: oran sonsuz (en küçüğü etkilemez)
        ratio = long_side / (np.abs(yc - horizon_y) + c)
    return {"enabled": True, "frame_size": list(size), "horizon_y": horizon_y, "c": c,
            "band": [int(math.floor(yc.min() - margin * span)), int(math.ceil(yc.max() + margin * span))],
            "min_ratio": floor3(ratio.min() / (1 + margin))}


def step_table(set_keys, variants, parts):
    """Resmi eşleştirmeyle adım tablosu. variants: [(ad, filters sözlüğü)]. İlk satır temel."""
    print(f"  {'adım':20s} " + " ".join(f"{k[:14]:>22s}" for k in set_keys))
    base, res = {}, {}
    for label, f in variants:
        cells, losses, means = [], [], []
        for key in set_keys:
            tp, total, mc, _ = score_mask(key, mask_fn(key, f, f["dedupe_iou"]), parts)
            base.setdefault(key, tp)
            cells.append(f"{tp:4d}/{total} k{base[key] - tp:+d} a{mc:6.0f}")
            losses.append(base[key] - tp); means.append(mc)
        res[label] = (losses, means)
        print(f"  {label:20s} " + " ".join(f"{c:>22s}" for c in cells) + f"   ort. aday {np.mean(means):6.1f}",
              flush=True)
    return res


def run_position(set_keys, stage, cs, c_final, margin, write_config):
    as_num = lambda v: int(v) if float(v).is_integer() else v      # JSON'da 80.0 değil 80
    cs = [as_num(c) for c in cs]
    c_final = None if c_final is None else as_num(c_final)
    f0 = load_config()["filters"]
    base = dict(f0, position=None, cross_group_dedupe=False)          # a-e (bugünkü filtreler)
    sizes = {frame_size(k) for k in set_keys}
    if len(sizes) != 1:
        raise SystemExit(f"Setlerin kare boyutları farklı: {sizes}")
    size = sizes.pop()                                                 # eşikler bu boyut için geçerli
    horizon_y = size[1] / 2                                            # kamera eğimi 0 (collect_data.py, live.py)
    horizon_y = int(horizon_y) if horizon_y == int(horizon_y) else horizon_y
    if stage == "check":
        S, N = [], []
        for key in set_keys:                                           # levhalar: train; levha olmayanlar:
            s_, n_ = position_data(key, base, [0], [1, 2])             # val ve test levhası olmayan kareler
            S.append(s_); N.append(n_)
        S, N = np.concatenate(S), np.concatenate(N)
        print(f"\nKONUM check: eşikler train levhalarından (n={len(S)}), c seçimi levha olmayan adaylarda "
              f"(n={len(N)}, val/test levhası olmayan kareler), ufuk y = {horizon_y}, pay %{margin * 100:.0f}")
        print(f"  {'c':>5s} {'bant':>12s} {'oran >=':>9s} {'atılan (levha olmayan)':>24s}")
        best = None
        for c in cs:
            p = position_thresholds(S, c, margin, horizon_y, size)
            r = 1 - position_mask(N, p).mean()
            print(f"  {c:5g} {str(p['band']):>12s} {p['min_ratio']:9.3f} {r * 100:23.1f}%")
            if best is None or r > best[0]:
                best = (r, c, p)
        r, c, p = best
        print(f"\nSeçilen c = {c:g} (en çok atan). Val kontrolü (bir kez, resmi eşleştirme):")
        step_table(set_keys, [("temel (a-e)", base), (f"+konum c={c:g}", dict(base, position=p))], ["val"])
        return c
    S = np.concatenate([position_data(key, base, [0, 1], [2])[0] for key in set_keys])
    p = position_thresholds(S, c_final, margin, horizon_y, size)
    print(f"\nKONUM final: c = {c_final:g}, eşikler train + val levhalarından (n={len(S)}): bant {p['band']}, "
          f"oran >= {p['min_ratio']}  | kayıp train + val, resmi eşleştirme")
    res = step_table(set_keys, [("temel (a-e)", base), ("+konum", dict(base, position=p)),
                                ("+gruplar arası tekrar", dict(base, position=p, cross_group_dedupe=True))],
                     ["train", "val"])
    lossless = all(x == 0 for x in res["+konum"][0])                 # JSON'a yazılan: konum açık, gruplar arası kapalı
    if write_config:
        if not lossless:
            print("\nKAYIP VAR: JSON'a yazılmadı.")
            return
        th = json.loads(json.dumps(f0))
        th["cross_group_dedupe"] = False      # ölçüldü: 6 sette 937 aday (%0,022), süre artıyor -> kapalı (11 Aralık)
        th["position"] = p
        write_filters_config(th)


def run_options(set_keys):
    """Kayıplı seçenekler (sadece ölçüm, uygulanmaz): bugünkü JSON'a göre kayıp ve karede aday."""
    f0 = load_config()["filters"]
    print("\nKAYIPLI SEÇENEKLER (uygulanmadı; kayıp train + val, resmi eşleştirme, temel = bugünkü JSON)")
    step_table(set_keys, [("temel (JSON)", f0), ("tekrar 0,95", dict(f0, dedupe_iou=0.95)),
                          ("min_side 24", dict(f0, min_side=24)), ("min_side 28", dict(f0, min_side=28))],
               ["train", "val"])


def write_filters_config(th):
    """JSON'daki "filters" bölümünü hesaplanan eşiklerle değiştirir (dosyanın geri kalanına dokunmaz)."""
    text = CONFIG_FILE.read_text(encoding="utf-8")
    g = lambda d: "{" + ", ".join(f'"{k}": {json.dumps(d[k])}' for k in GROUPS) + "}"
    block = ('"filters": {\n'
             f'    "min_side": {th["min_side"]},\n'
             f'    "border_tol": {th["border_tol"]},\n'
             f'    "max_long": {g(th["max_long"])},\n'
             f'    "aspect": {g(th["aspect"])},\n'
             f'    "min_extent": {g(th["min_extent"])},\n'
             f'    "dedupe_iou": {th["dedupe_iou"]}'
             + (f',\n    "cross_group_dedupe": {json.dumps(th["cross_group_dedupe"])}' if "cross_group_dedupe" in th else "")
             + (f',\n    "position": {json.dumps(th["position"])}' if "position" in th else "")
             + '\n  }')
    new, n = re.subn(r'"filters":\s*\{[^{}]*(\{[^{}]*\}[^{}]*)*\}', block, text, count=1)
    assert n == 1, "JSON'da filters bölümü bulunamadı"
    json.loads(new)                                     # geçerli JSON mu?
    CONFIG_FILE.write_text(new, encoding="utf-8", newline="\n")
    print(f"\nYazıldı: {CONFIG_FILE} (filters)")


# ---------------------------------------------------------------- gökyüzü kırpma (ROI, 11 Aralık)
def roi_key(r):
    """ROI ayarının karşılaştırma için özü: kapalıysa None (eski kayıtlarda alan yok = kapalı)."""
    if not r or not r.get("enabled", False):
        return None
    return tuple(round(float(r[k]), 6) for k in ("x_min", "x_max", "y_min", "y_max"))


def roi_from_labels(set_keys, parts, margin, shift):
    """Kesim çizgileri, seçilen parçalardaki sayılan etiketlerden (kısa kenar >= değerlendirme sınırı):
    alt sınırlar min(değer / (1 + pay), değer - kayma), üst sınırlar max(değer * (1 + pay), değer + kayma),
    dışa doğru yuvarlanmış ve kareyle sınırlı. Dönüş: piksel [x1, y1, x2, y2], etiket uçları, kare boyutu."""
    pn = [PART_NO[p] for p in parts]
    B = np.concatenate([g[counted(g, pn)][:, 3:7] for g in
                        (np.load(CACHE_DIR / f"{k}_labels.npz")["gt"] for k in set_keys)]).astype(np.float64)
    sizes = {frame_size(k) for k in set_keys}
    if len(sizes) != 1:
        raise SystemExit(f"Setlerin kare boyutları farklı: {sizes}")
    w, h = sizes.pop()
    ext = (B[:, 0].min(), B[:, 1].min(), B[:, 2].max(), B[:, 3].max())
    lo = lambda v: max(0, int(min(math.floor(v / (1 + margin)), math.floor(v - shift))))
    hi = lambda v, lim: min(lim, int(max(math.ceil(v * (1 + margin)), math.ceil(v + shift))))
    return [lo(ext[0]), lo(ext[1]), hi(ext[2], w), hi(ext[3], h)], ext, (w, h), len(B)


def roi_fractions(px, w, h):
    """JSON'daki biçim (karenin oranı); preprocess.roi_bounds ile aynı pikseli verdiği kontrol edilir."""
    fr = [round(px[0] / w, 6), round(px[2] / w, 6), round(px[1] / h, 6), round(px[3] / h, 6)]
    back = [int(round(fr[0] * w)), int(round(fr[2] * h)), int(round(fr[1] * w)), int(round(fr[3] * h))]
    assert back == px, (back, px)
    return fr


def run_roi(set_keys, stage, margin, shift):
    sel = ["train"] if stage == "check" else ["train", "val"]
    px, ext, (w, h), n = roi_from_labels(set_keys, sel, margin, shift)
    print(f"\nROI {stage}: etiketler {'+'.join(sel)} (n={n}, 6 set), pay %{margin * 100:.0f}, kayma payı {shift:g} px")
    print(f"  etiket uçları: x {ext[0]:.1f}-{ext[2]:.1f}, y {ext[1]:.1f}-{ext[3]:.1f}  (kare {w}x{h})")
    kept = (px[2] - px[0]) * (px[3] - px[1]) / (w * h)
    print(f"  kesim (piksel): x {px[0]}-{px[2]}, y {px[1]}-{px[3]}  -> işlenen alan karenin %{kept * 100:.1f}'i")
    fr = roi_fractions(px, w, h)
    print(f"  JSON biçimi (x_min x_max y_min y_max): {' '.join(f'{v:g}' for v in fr)}")
    if stage == "check":
        V = np.concatenate([g[counted(g, [PART_NO['val']])][:, 3:7] for g in
                            (np.load(CACHE_DIR / f"{k}_labels.npz")["gt"] for k in set_keys)])
        out = ((V[:, 0] < px[0]) | (V[:, 1] < px[1]) | (V[:, 2] > px[2]) | (V[:, 3] > px[3])).sum()
        print(f"  val etiketlerinden kesimin dışına taşan: {out} / {len(V)}")
    return fr


def run_current(set_keys):
    """Bugünkü JSON filtreleriyle (konum dahil) kayıttaki adayların puanı: bulunan / sayılan, karede aday."""
    f0 = load_config()["filters"]
    print(f"\nKAYIT: {CACHE_DIR}  (filtreler: bugünkü JSON; kayıp sütunu bu tablonun ilk satırına göre)")
    step_table(set_keys, [("bugünkü JSON", f0)], ["train", "val"])


def speed(set_key, step, rois, parallel_ab=False, msers=(), options=False):
    """Seçeneklerin detect() süresi: AYNI karelerde, AYNI programda (ortam hepsini eşit etkilesin).
    rois: ROI seçenekleri ("yok" = ROI kapalı). parallel_ab: aday üretimi seri / paralel (geri kalan JSON).
    options: aday azaltma anahtarları kapalı / birleşim 1 / 2 / 3 (REDUCTION_COMBOS); renk maskesinin
    gerçek maliyeti 1 ile 3'ün farkında görülür (ikisinde de büyük kutu kuralı var, 1'de renk de var).
    İçinde test levhası olan kareler kullanılmaz (etiket sadece bunu ayırmak için okunur). Her karede
    seçenekler dönüşümlü sırayla çalışır (sıra etkisi olmasın)."""
    base = load_config()
    if options:
        variants = [("kapalı", base)]
        for name, keys in REDUCTION_COMBOS.items():
            c = copy.deepcopy(base)
            for k in keys:
                c["filters"][k]["enabled"] = True
            variants.append((name, c))
        rois = []
    elif parallel_ab:
        variants = [("seri", dict(base, parallel=False)), ("paralel", dict(base, parallel=True))]
        rois = []
    elif msers:
        variants = [("şu an", base)]
        for spec in msers:                                       # AD:delta,min_area,max_area,scale
            name, vals = spec.split(":")
            c = copy.deepcopy(base)
            c["hiz_30_candidates"]["mser"] = mser_variant(base, vals)
            variants.append((name, c))
        rois = []
    else:
        no_roi = copy.deepcopy(base)
        no_roi["preprocess"]["roi"]["enabled"] = False
        variants = [("yok", no_roi)]
    for spec in rois:
        name, vals = spec.split(":")
        c = copy.deepcopy(base)
        c["preprocess"]["roi"] = dict(zip(("x_min", "x_max", "y_min", "y_max"), map(float, vals.split(","))), enabled=True)
        variants.append((name, c))
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    gt = np.load(CACHE_DIR / f"{set_key}_labels.npz")["gt"]
    test_frames = set(gt[gt[:, 1] == 2][:, 0].astype(int).tolist())
    idx = [i for i in range(0, len(d["frames"]), step) if i not in test_frames]
    times = {n: [] for n, _ in variants}
    ncand = {n: [] for n, _ in variants}
    for j, i in enumerate(idx):
        sess, stem = str(d["frames"][i]).split("/")
        img = read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR)
        if j == 0:                                     # ısınma: ilk karede hepsi bir kez, ölçülmeden
            for _, c in variants:
                detect(img, c)
        k = j % len(variants)
        for name, c in variants[k:] + variants[:k]:
            t0 = time.perf_counter()
            boxes = detect(img, c)
            times[name].append((time.perf_counter() - t0) * 1000)
            ncand[name].append(len(boxes))
    print(f"\nHIZ: {set_key}, {step} karede bir, {len(idx)} kare (test levhası olan kareler hariç), aynı programda")
    ref = np.mean(times[variants[0][0]])
    for name, _ in variants:
        t = np.array(times[name])
        print(f"  {name:8s} ort {t.mean():6.1f}  medyan {np.median(t):6.1f}  p95 {np.percentile(t, 95):6.1f}  "
              f"en kötü {t.max():6.1f} ms   ilk satıra göre {100 * (t.mean() - ref) / ref:+5.1f}%   "
              f"karede aday {np.mean(ncand[name]):6.1f}", flush=True)


def part_times(set_key, step):
    """detect() içindeki parçaların süresi (JSON'daki ayarlarla) ve aday üretiminin iş parçacıklarıyla
    aynı anda çalıştırılması (deneme; detect.py değişmez). Aynı karelerde, aynı programda; seri ve paralel
    her karede dönüşümlü. OpenCV'nin kendi iş parçacığı sayısı hem varsayılanla hem 1 ile denenir.
    İçinde test levhası olan kareler kullanılmaz."""
    cfg = load_config()
    c = cfg["hiz_30_candidates"]
    jobs = {
        "kırmızı": lambda p: red_candidates(p["hsv"], cfg),
        "mavi": lambda p: blue_candidates(p["hsv"], cfg),
        "kenar": lambda p: edge_candidates(p["gray"], c["edge"]),
        "MSER": lambda p: mser_candidates(p["gray"], c["mser"]),
        "gri": lambda p: gray_candidates(p["hsv"], c["gray_mask"]),
    }
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    gt = np.load(CACHE_DIR / f"{set_key}_labels.npz")["gt"]
    test_frames = set(gt[gt[:, 1] == 2][:, 0].astype(int).tolist())
    idx = [i for i in range(0, len(d["frames"]), step) if i not in test_frames]
    imgs = []
    for i in idx:
        sess, stem = str(d["frames"][i]).split("/")
        imgs.append(read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR))
    default_threads = cv2.getNumThreads()
    pool = ThreadPoolExecutor(max_workers=len(jobs))
    print(f"\nPARÇALAR: {set_key}, {step} karede bir, {len(imgs)} kare (test levhası olan kareler hariç); "
          f"OpenCV iş parçacığı varsayılanı {default_threads}, işlemci {os.cpu_count()}")
    for n_cv in (default_threads, 1):
        cv2.setNumThreads(n_cv)
        T = {k: [] for k in ["hazırlama", *jobs, "filtreler", "üretim seri", "üretim paralel", "en uzun parça"]}
        same = 0
        for j, img in enumerate(imgs):
            p = prepare(img, cfg)
            for _ in range(2 if j == 0 else 1):             # ilk karede bir kez ısınma
                order = ["seri", "paralel"] if j % 2 == 0 else ["paralel", "seri"]
                res = {}
                for mode in order:
                    t0 = time.perf_counter()
                    if mode == "seri":
                        out, part_t = {}, {}
                        for k, f in jobs.items():
                            t1 = time.perf_counter()
                            out[k] = f(p)
                            part_t[k] = (time.perf_counter() - t1) * 1000
                    else:
                        futs = {k: pool.submit(f, p) for k, f in jobs.items()}
                        out = {k: fu.result() for k, fu in futs.items()}
                    res[mode] = ((time.perf_counter() - t0) * 1000, out)
            t0 = time.perf_counter()
            prepare(img, cfg)
            t_prep = (time.perf_counter() - t0) * 1000
            out = res["seri"][1]
            same += all(res["seri"][1][k] == res["paralel"][1][k] for k in jobs)
            groups = {"red": out["kırmızı"], "blue": out["mavi"],
                      "hiz_30": (out["kenar"][0] + out["MSER"][0] + out["gri"][0], out["kenar"][1] + out["MSER"][1] + out["gri"][1])}
            groups = {n: {"boxes": shift_boxes(b, p["offset"]), "areas": list(a)} for n, (b, a) in groups.items()}
            t0 = time.perf_counter()
            apply_filters(groups, cfg, img.shape)
            T["filtreler"].append((time.perf_counter() - t0) * 1000)
            T["hazırlama"].append(t_prep)
            for k in jobs:
                T[k].append(part_t[k])
            T["üretim seri"].append(res["seri"][0])
            T["üretim paralel"].append(res["paralel"][0])
            T["en uzun parça"].append(max(part_t.values()))
        print(f"\n  OpenCV iş parçacığı = {n_cv}   (seri ve paralel sonuç aynı: {same}/{len(imgs)} kare)")
        for k, v in T.items():
            v = np.array(v)
            print(f"    {k:15s} ort {v.mean():6.1f} ms   medyan {np.median(v):6.1f}   p95 {np.percentile(v, 95):6.1f}")
        hz, f, sr, pr = (np.mean(T[k]) for k in ("hazırlama", "filtreler", "üretim seri", "üretim paralel"))
        print(f"    -> detect tahmini (hazırlama + üretim + filtreler): seri {hz + sr + f:6.1f} ms, paralel {hz + pr + f:6.1f} ms "
              f"({100 * (pr - sr) / (hz + sr + f):+.1f}%)")
    cv2.setNumThreads(default_threads)
    pool.shutdown()


def hiz30_job_names(cfg):
    """hiz30_jobs() ile aynı sırada iş adları (kenar, MSER ya da karma MSER'in iki işi, gri)."""
    c = cfg["hiz_30_candidates"]
    names = []
    if "edge" in c["methods"]:
        names.append("kenar")
    if "mser" in c["methods"]:
        m = c["mser"]
        if float(m.get("scale", 1)) != 1 and m.get("full_band", {}).get("enabled", False):
            names += ["MSER küçük (bant dışı)", "MSER bant (tam boyut)"]
        else:
            names.append("MSER")
    if "gray_mask" in c["methods"]:
        names.append("gri")
    return names


def job_times(set_keys, step, top):
    """detect()'in gerçekten çalıştırdığı aday işlerinin (candidate_jobs) kare kare süresi ve ürettiği kutu
    sayısı; ayrıca aynı karede detect()'in parçaları (hazırlama, aday üretimi, filtreler) ve tam detect() süresi.
    JSON'daki ayarlarla; işler burada SIRAYLA ölçülür (hangi işin pahalı olduğunu görmek için), aday üretimi
    ve detect() ise JSON'daki gibi (parallel). Oturum bazında özet: en yavaş ve en hızlı oturumlar.
    İçinde test levhası olan kareler kullanılmaz."""
    cfg = load_config()
    names = ["kırmızı", "mavi", *hiz30_job_names(cfg)]
    stages = ["hazırlama", "üretim (detect gibi)", "filtreler"]
    for set_key in set_keys:
        d = np.load(CACHE_DIR / f"{set_key}.npz")
        gt = np.load(CACHE_DIR / f"{set_key}_labels.npz")["gt"]
        test_frames = set(gt[gt[:, 1] == 2][:, 0].astype(int).tolist())
        idx = [i for i in range(0, len(d["frames"]), step) if i not in test_frames]
        rows = []                                    # (oturum, detect ms, {parça/iş: ms}, {parça/iş: kutu})
        for n, i in enumerate(idx):
            sess, stem = str(d["frames"][i]).split("/")
            img = read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR)
            for _ in range(2 if n == 0 else 1):     # ilk karede bir kez ısınma
                t0 = time.perf_counter()
                p = prepare(img, cfg)
                t_prep = (time.perf_counter() - t0) * 1000
                jobs = candidate_jobs(p, cfg)
                assert len(jobs) == len(names), (len(jobs), names)
                ms, cnt = {}, {}
                for name, (_, job) in zip(names, jobs):
                    t0 = time.perf_counter()
                    boxes, _ = job()
                    ms[name] = (time.perf_counter() - t0) * 1000
                    cnt[name] = len(boxes)
                t0 = time.perf_counter()
                groups = generate_candidates(img, cfg)
                ms["üretim (detect gibi)"] = (time.perf_counter() - t0) * 1000
                cnt["üretim (detect gibi)"] = sum(len(g["boxes"]) for g in groups.values())
                t0 = time.perf_counter()
                kept = apply_filters(groups, cfg, img.shape)
                ms["filtreler"] = (time.perf_counter() - t0) * 1000
                cnt["filtreler"] = len(kept)
                ms["hazırlama"], cnt["hazırlama"] = t_prep, 0
                t0 = time.perf_counter()
                detect(img, cfg)
                t_det = (time.perf_counter() - t0) * 1000
            rows.append((sess, t_det, ms, cnt))
        print(f"\nİŞ SÜRELERİ: {set_key}, {step} karede bir, {len(rows)} kare (test levhası olan kareler hariç); "
              f"işler sırayla ölçüldü, detect() JSON ayarıyla (parallel: {bool(cfg.get('parallel'))})")
        print(f"  {'':24s} {'ort ms':>7s} {'medyan':>7s} {'p95':>7s} {'kutu/kare':>9s}")
        det = np.array([r[1] for r in rows])
        print(f"  {'detect()':24s} {det.mean():7.1f} {np.median(det):7.1f} {np.percentile(det, 95):7.1f}")
        for k in stages + names:
            if k == names[0]:
                print("  işler (sırayla, tek tek):")
            v = np.array([r[2][k] for r in rows])
            c = np.mean([r[3][k] for r in rows])
            print(f"  {k:24s} {v.mean():7.1f} {np.median(v):7.1f} {np.percentile(v, 95):7.1f} {c:9.0f}")
        by = {}
        for r in rows:
            by.setdefault(r[0], []).append(r)
        cols = ["üretim (detect gibi)", "filtreler", *names]
        summ = sorted(((s, np.mean([r[1] for r in rs]), {k: np.mean([r[2][k] for r in rs]) for k in cols},
                        {k: np.mean([r[3][k] for r in rs]) for k in cols}, len(rs)) for s, rs in by.items()),
                      key=lambda x: -x[1])
        short = {k: k.split(" ")[0] + (" bant" if "bant (" in k else " küçük" if "küçük" in k else "") for k in cols}
        head = "".join(f" {short[k]:>12s}" for k in cols)
        print(f"\n  Oturum bazında (ms; parantezde kutu/kare). En yavaş {top} ve en hızlı {top}:")
        print(f"  {'oturum':40s} {'kare':>4s} {'detect':>7s}{head}")
        shown = summ[:top] + [None] + summ[-top:] if len(summ) > 2 * top else summ
        for x in shown:
            if x is None:
                print("  ...")
                continue
            s, t_det, ms, cnt, n = x
            cells = "".join(f" {ms[k]:5.1f}({cnt[k]:5.0f})" for k in cols)
            print(f"  {s:40s} {n:4d} {t_det:7.1f}{cells}")


def candidate_counts(set_keys, step, top_share, show_val=False):
    """Filtreden sonra kalan adaylar nereden geliyor: grup ve yöntem (iş) başına sayı, tekrar silme eşiği
    gevşetilse kaç aday kalır ve kaç levha görünümü hâlâ eşleşir, kaç kutu başka bir kutunun tamamen içinde.
    Aday sayısı en yüksek karelerde (üst top_share) ayrıca. Keşif aşamasında SADECE train levhaları gösterilir
    (seçim train'den yapılır); val yalnızca seçimden sonra son kontrol için show_val ile açılır.
    İçinde test levhası olan kareler kullanılmaz. JSON'daki ayarlarla."""
    cfg = load_config()
    f = cfg["filters"]
    names = ["kırmızı", "mavi", *hiz30_job_names(cfg)]
    thrs = [f["dedupe_iou"], 0.9, 0.8, 0.7, 0.5]
    for set_key in set_keys:
        d = np.load(CACHE_DIR / f"{set_key}.npz")
        gt = np.load(CACHE_DIR / f"{set_key}_labels.npz")["gt"]
        test_frames = set(gt[gt[:, 1] == 2][:, 0].astype(int).tolist())
        idx = [i for i in range(0, len(d["frames"]), step) if i not in test_frames]
        frames = []
        for i in idx:
            sess, stem = str(d["frames"][i]).split("/")
            img = read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            p = prepare(img, cfg)
            gids, boxes, areas, src = [], [], [], []
            per_job = {}
            for name, (grp, job) in zip(names, candidate_jobs(p, cfg)):
                b, a = job()
                b = shift_boxes(b, p["offset"])
                per_job[name] = len(b)
                gids += [GROUPS.index(grp)] * len(b)
                boxes += list(b)
                areas += list(a)
                src += [name] * len(b)
            # grup sırasına diz (apply_filters ile aynı)
            order = np.argsort(np.asarray(gids), kind="stable")
            gids = np.asarray(gids)[order]
            b = np.asarray(boxes, np.int64).reshape(-1, 4)[order]
            areas = [areas[k] for k in order]
            src = [src[k] for k in order]
            keep0 = candidate_mask(gids, b, areas, f, w, h) if len(b) else np.zeros(0, bool)
            kept = {}
            for thr in thrs:
                kept[thr] = dedupe_frame(gids, b, keep0, dict(f, dedupe_iou=thr)) if len(b) else keep0
            k97 = kept[thrs[0]]
            assert int(k97.sum()) == len(detect(img, cfg)), "sayım detect() ile aynı değil"
            # tamamen içinde kalanlar (aynı grupta, 0.97 sonrası)
            inside = 0
            for gi in range(len(GROUPS)):
                ii = np.where(k97 & (gids == gi))[0]
                if len(ii) > 1:
                    bb = b[ii].astype(np.float64)
                    ix = np.clip(np.minimum(bb[:, None, 2], bb[None, :, 2]) - np.maximum(bb[:, None, 0], bb[None, :, 0]), 0, None)
                    iy = np.clip(np.minimum(bb[:, None, 3], bb[None, :, 3]) - np.maximum(bb[:, None, 1], bb[None, :, 1]), 0, None)
                    ar = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
                    contained = (ix * iy >= ar[:, None] - 1e-6) & (ar[None, :] > ar[:, None])
                    inside += int(contained.any(axis=1).sum())
            # sayılan levhalar (train/val, kısa kenar >= kural) ve eşleşme
            g = gt[(gt[:, 0] == i) & np.isin(gt[:, 1], [0, 1])]
            g = g[np.minimum(g[:, 5] - g[:, 3], g[:, 6] - g[:, 4]) >= RULE["min_side"]]
            match = {thr: [] for thr in thrs}
            src_hit = []
            for row in g:
                for thr in thrs:
                    kb = b[kept[thr]]
                    ok = len(kb) and iou_matrix(row[None, 3:7], kb).max() >= RULE["match_iou"]
                    match[thr].append((int(row[1]), bool(ok)))
                kb = b[k97]
                if len(kb):
                    io = iou_matrix(row[None, 3:7], kb)[0]
                    hit = {src[j] for j, v in zip(np.where(k97)[0], io) if v >= RULE["match_iou"]}
                else:
                    hit = set()
                src_hit.append((int(row[1]), hit))
            frames.append({"sess": sess, "kept": {t_: int(k.sum()) for t_, k in kept.items()},
                           "grp": [int((k97 & (gids == gi)).sum()) for gi in range(len(GROUPS))],
                           "src": {n: int(sum(1 for j in np.where(k97)[0] if src[j] == n)) for n in names},
                           "job": per_job, "inside": inside, "match": match, "hit": src_hit})
        n = len(frames)
        k = np.array([fr["kept"][thrs[0]] for fr in frames])
        cut = np.quantile(k, 1 - top_share)
        top = [fr for fr in frames if fr["kept"][thrs[0]] >= cut]
        print(f"\nADAY DAĞILIMI: {set_key}, {step} karede bir, {n} kare (test levhası olan kareler hariç)")
        print(f"  karede aday: ort {k.mean():.1f}, medyan {np.median(k):.0f}, p95 {np.percentile(k, 95):.0f}, en çok {k.max()}; "
              f"en kalabalık %{top_share * 100:.0f} ({len(top)} kare): ort {np.mean([fr['kept'][thrs[0]] for fr in top]):.1f}")
        print(f"  {'':26s} {'filtreden önce':>15s} {'sonra (hepsi)':>14s} {'pay':>5s} {'sonra (kalabalık)':>18s} {'pay':>5s}")
        tk, tt = k.mean(), np.mean([fr["kept"][thrs[0]] for fr in top])
        for gi, gname in enumerate(GROUPS):
            a1 = np.mean([fr["grp"][gi] for fr in frames]); a2 = np.mean([fr["grp"][gi] for fr in top])
            print(f"  grup {gname:21s} {'':>15s} {a1:14.1f} {100 * a1 / tk:4.0f}% {a2:18.1f} {100 * a2 / tt:4.0f}%")
        for nm in names:
            b0 = np.mean([fr["job"][nm] for fr in frames])
            a1 = np.mean([fr["src"][nm] for fr in frames]); a2 = np.mean([fr["src"][nm] for fr in top])
            print(f"  iş {nm:23s} {b0:15.1f} {a1:14.1f} {100 * a1 / tk:4.0f}% {a2:18.1f} {100 * a2 / tt:4.0f}%")
        ins = np.mean([fr["inside"] for fr in frames]); ins_t = np.mean([fr["inside"] for fr in top])
        print(f"  aynı grupta başka kutunun tamamen içinde: {ins:.1f} / kare (kalabalık: {ins_t:.1f})")
        parts = (0, 1) if show_val else (0,)
        print(f"\n  Tekrar silme eşiği (grup içi) gevşetilirse  [bulunan / sayılan görünüm"
              f"{'' if show_val else ', sadece train (val son kontrolde: --show-val)'}]")
        print(f"  {'eşik':>6s} {'karede aday':>12s} {'kalabalık':>10s} {'train':>12s}" + (f" {'val':>12s}" if show_val else ""))
        for thr in thrs:
            a1 = np.mean([fr["kept"][thr] for fr in frames]); a2 = np.mean([fr["kept"][thr] for fr in top])
            res = []
            for part in parts:
                ms = [ok for fr in frames for pp, ok in fr["match"][thr] if pp == part]
                res.append(f"{sum(ms)}/{len(ms)}")
            print(f"  {thr:6.2f} {a1:12.1f} {a2:10.1f} " + " ".join(f"{r:>12s}" for r in res))
        print(f"\n  Bulunan levha görünümlerini hangi iş buluyor (0.97 sonrası" + ("; train / val ayrı):" if show_val else "; sadece train):"))
        for part, pname in ((0, "train"), (1, "val"))[:len(parts)]:
            hs = [hit for fr in frames for pp, hit in fr["hit"] if pp == part and hit]
            if not hs:
                continue
            cells = []
            for nm in names:
                any_ = sum(nm in h for h in hs); only = sum(h == {nm} for h in hs)
                cells.append(f"{nm} {any_} (tek {only})")
            print(f"    {pname} ({len(hs)} bulunan): " + ", ".join(cells))


MS_PER_CAND = 0.064   # aday başına hat süresi (features), canlı videodan kaba HESAP (13 Aralık); kesin değer hedef makinede


def sign_keys(set_key, frame_ids, by_frame):
    """Kayıttaki etiket satırlarının levha anahtarları (oturum bazında kayıp için). cache_labels ile aynı sıra."""
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    keys = {}
    for i in frame_ids:
        sess, stem = str(d["frames"][i]).split("/")
        signs = json.loads((RAW_DIR / sess / "labels" / f"{stem}.json").read_text(encoding="utf-8"))["signs"]
        assert len(signs) == len(by_frame[i]), f"etiket sırası tutmuyor: {sess}/{stem}"
        keys[i] = [(sess, s["key"]) for s in signs]
    return keys


def sign_mask(hsv, df, cfg=None):
    """Piksel maskesi. df = (s_max, v_min): beyaz (S <= s_max ve V >= v_min).
    df = ("renk",): levha rengi = beyaz (S <= 40, V >= 90) YA DA kırmızı YA DA mavi (JSON color_masks eşikleri)."""
    if df[0] != "renk":
        return (hsv[..., 1] <= df[0]) & (hsv[..., 2] >= df[1])
    cfg = cfg or load_config()
    m = cv2.inRange(hsv, (0, 0, 90), (179, 40, 255))          # cv2.inRange: numpy sürümüyle birebir aynı, daha hızlı
    for name in ("red", "blue"):
        c = cfg["color_masks"][name]
        for lo, hi in c["h_ranges"]:
            m |= cv2.inRange(hsv, (lo, c["s_min"], c["v_min"]), (hi, 255, 255))
    return m > 0


def white_ratio(img_bgr, boxes, s_max, v_min):
    """Kutu içi beyazlık oranı: (S <= s_max ve V >= v_min) piksel sayısı / kutu alanı. Toplam tablo ile."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)).astype(np.uint8)
    ii = cv2.integral(m)
    b = np.asarray(boxes, np.int64).reshape(-1, 4)
    h, w = m.shape
    x1, y1 = np.clip(b[:, 0], 0, w), np.clip(b[:, 1], 0, h)
    x2, y2 = np.clip(b[:, 2], 0, w), np.clip(b[:, 3], 0, h)
    s = ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]
    return s / np.maximum((x2 - x1) * (y2 - y1), 1)


def white_dist(set_keys, step, defs):
    """Beyazlık oranının dağılımı (SADECE train): her sayılan train levhası için onu bulan adaylar arasındaki
    EN YÜKSEK beyazlık (levha, eşik bunun altındaysa kalır) ve levha olmayan adayların (hiçbir etiketle
    IoU >= 0,1 vermeyen, test levhası olmayan karelerde) beyazlığı. Grup ve sınıf başına. defs: [(s_max, v_min)]."""
    f0 = load_config()["filters"]
    ths = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
    cfg = load_config()
    for df in defs:
        sign = {}            # (grup, sınıf) -> [en yüksek beyazlık]
        non = {g: [] for g in GROUPS}
        for set_key in set_keys:
            d = np.load(CACHE_DIR / f"{set_key}.npz")
            start, cand, area, by_frame, names = load_set(set_key)
            keep = mask_fn(set_key, f0, f0["dedupe_iou"])(start, cand, area)
            for i in range(0, len(by_frame), step):
                g = by_frame[i]
                if (g[:, 1] == 2).any():
                    continue
                s_, e_ = start[i], start[i + 1]
                k = keep[s_:e_]
                if not k.any():
                    continue
                boxes = cand[s_:e_][k, 1:]
                gids = cand[s_:e_][k, 0].astype(int)
                sess, stem = str(d["frames"][i]).split("/")
                hsv = cv2.cvtColor(read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR), cv2.COLOR_BGR2HSV)
                ii = cv2.integral(sign_mask(hsv, df, cfg).astype(np.uint8))
                bb = np.asarray(boxes, np.int64).reshape(-1, 4)
                hh, ww = hsv.shape[:2]
                x1, y1 = np.clip(bb[:, 0], 0, ww), np.clip(bb[:, 1], 0, hh)
                x2, y2 = np.clip(bb[:, 2], 0, ww), np.clip(bb[:, 3], 0, hh)
                wr = (ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]) / np.maximum((x2 - x1) * (y2 - y1), 1)
                io = iou_matrix(g[:, 3:7], boxes) if len(g) else np.zeros((0, len(boxes)))
                for j in np.where(counted(g, [0]))[0]:
                    hit = io[j] >= RULE["match_iou"]
                    if hit.any():
                        best = int(np.argmax(np.where(hit, wr, -1)))
                        sign.setdefault((GROUPS[gids[best]], names[int(g[j, 2])]), []).append(float(wr[best]))
                bg = (io < 0.1).all(axis=0) if len(g) else np.ones(len(boxes), bool)
                for gi in range(len(GROUPS)):
                    non[GROUPS[gi]] += wr[bg & (gids == gi)].tolist()
            print(f"  {set_key} tamam", flush=True)
        title = "LEVHA RENGİ (beyaz 40,90 + kırmızı + mavi)" if df[0] == "renk" else f"BEYAZLIK (S <= {df[0]}, V >= {df[1]})"
        print(f"\n{title}; {step} karede bir, sadece train, test levhası olan kareler hariç")
        print("  Levhalar (onu bulan adaylar arasında EN YÜKSEK beyazlık): sayı, en düşük, %1, %5, %10, medyan")
        for (gname, cls), v in sorted(sign.items()):
            v = np.array(v)
            print(f"    {gname:7s} {cls:12s} {len(v):5d}  {v.min():.3f} {np.percentile(v, 1):.3f} {np.percentile(v, 5):.3f} "
                  f"{np.percentile(v, 10):.3f} {np.median(v):.3f}")
        print("  Eşiğin altında kalan pay: levha olmayan adaylar (atılır) / levhalar (kaybolur)")
        print(f"    {'grup':7s} {'aday':>8s} " + " ".join(f"{t:>11g}" for t in ths))
        for gname in GROUPS:
            nv = np.array(non[gname])
            sv = np.array([x for (gg, _), v in sign.items() if gg == gname for x in v])
            if not len(nv):
                continue
            cells = " ".join(f"{100 * (nv < t).mean():4.0f}%/{int((sv < t).sum()):4d}" for t in ths)
            print(f"    {gname:7s} {len(nv):8d} {cells}")


def contain_remove(boxes, gids, keep, ratio, mode):
    """İç içe kutular (aynı grupta): bir kutu başka bir kutunun TAMAMEN içindeyse (kenarlar dahil) ve
    iç alan / dış alan >= ratio ise mode 'inner' içteki küçüğü, 'outer' dıştaki büyüğü atar.
    Kararlar aynı anda, verilen keep maskesindeki kutulara göre. Dönüş: atılacaklar maskesi."""
    out = np.zeros(len(boxes), bool)
    for gi in np.unique(gids[keep]) if keep.any() else []:
        ii = np.where(keep & (gids == gi))[0]
        if len(ii) < 2:
            continue
        b = boxes[ii].astype(np.float64)
        inside = ((b[:, None, 0] >= b[None, :, 0]) & (b[:, None, 1] >= b[None, :, 1]) &
                  (b[:, None, 2] <= b[None, :, 2]) & (b[:, None, 3] <= b[None, :, 3]))     # [i, j]: i, j'nin içinde
        ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        rel = inside & (ar[:, None] < ar[None, :]) & (ar[:, None] >= ratio * ar[None, :])
        out[ii] = rel.any(axis=1) if mode == "inner" else rel.any(axis=0)
    return out


def contain_variant(ratio, mode, f0):
    """option-loss seçeneği: bugünkü ayar + iç içe kutu atma. Her karenin süresi ölçülür (maliyet)."""
    def factory(key):
        base_fn = mask_fn(key, f0, f0["dedupe_iou"])

        def fn(start, cand, area):
            keep = base_fn(start, cand, area)
            out = keep.copy()
            times = np.zeros(len(start) - 1)
            for i in range(len(start) - 1):
                s, e = start[i], start[i + 1]
                if keep[s:e].sum() > 1:
                    t0 = time.perf_counter()
                    rm = contain_remove(cand[s:e, 1:], cand[s:e, 0], keep[s:e], ratio, mode)
                    times[i] = (time.perf_counter() - t0) * 1000
                    out[s:e] &= ~rm
            fn.times = times
            return out
        return fn
    return factory


WHITE_CACHE = {}   # (set, s_max, v_min) -> (aday başına beyazlık, kare başına süre ms)


def white_for_set(set_key, defs):
    """Kayıttaki bütün adayların beyazlığı (her tanım için), kare kare görüntü okunarak; bir kez hesaplanır.
    Süre: renk dönüşümü HARİÇ (detect'te zaten var) maske + toplam tablo + oranlar (ÖLÇÜM)."""
    todo = [df for df in defs if (set_key,) + df not in WHITE_CACHE]
    if not todo:
        return
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    start, cand = d["start"], d["cand"]
    cfg = load_config()
    wr = {df: np.zeros(len(cand)) for df in todo}
    tm = {df: np.zeros(len(start) - 1) for df in todo}
    for i in range(len(start) - 1):
        s, e = start[i], start[i + 1]
        if e == s:
            continue
        sess, stem = str(d["frames"][i]).split("/")
        hsv_full = cv2.cvtColor(read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR), cv2.COLOR_BGR2HSV)
        for df in todo:
            # renk: sadece ROI üzerinde (detect() de ROI'de çalışır; adaylar ROI içinde), kutular ROI'ye kaydırılır
            if df[0] == "renk":
                rx1, ry1, rx2, ry2 = roi_bounds(hsv_full.shape, cfg["preprocess"]["roi"])
                hsv = hsv_full[ry1:ry2, rx1:rx2]
            else:
                rx1 = ry1 = 0
                hsv = hsv_full
            b = cand[s:e, 1:].astype(np.int64) - np.array([rx1, ry1, rx1, ry1])
            h, w = hsv.shape[:2]
            x1, y1 = np.clip(b[:, 0], 0, w), np.clip(b[:, 1], 0, h)
            x2, y2 = np.clip(b[:, 2], 0, w), np.clip(b[:, 3], 0, h)
            t0 = time.perf_counter()
            m = sign_mask(hsv, df, cfg).astype(np.uint8)
            ii = cv2.integral(m)
            r = (ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]) / np.maximum((x2 - x1) * (y2 - y1), 1)
            tm[df][i] = (time.perf_counter() - t0) * 1000
            wr[df][s:e] = r
        if (i + 1) % 1000 == 0:
            print(f"  {set_key} beyazlık: {i + 1}/{len(start) - 1} kare", flush=True)
    for df in todo:
        WHITE_CACHE[(set_key,) + df] = (wr[df], tm[df])


def white_variant(s_max, v_min, thr, group, f0, all_defs):
    """option-loss seçeneği: bugünkü ayar + verilen grupta beyazlığı thr'nin altındaki adayları at."""
    gi = GROUPS.index(group)

    def factory(key):
        base_fn = mask_fn(key, f0, f0["dedupe_iou"])
        white_for_set(key, all_defs)
        wr, tm = WHITE_CACHE[(key, s_max, v_min) if s_max != "renk" else (key, "renk")]

        def fn(start, cand, area):
            keep = base_fn(start, cand, area)
            fn.times = tm
            return keep & ~((cand[:, 0] == gi) & (wr < thr))
        return fn
    return factory


def combo_variant(spec, f0, all_defs, group="hiz_30"):
    """option-loss birleşim seçeneği. spec: {'tekrar': eşik, 'beyaz': (s_max, v_min, eşik), 'ic'/'dis': oran}.
    Sıra: tekrar silme (eşikle) -> beyazlık (verilen grupta) -> iç içe (kalan kutulara göre).
    Maliyet: beyazlık + iç içe süreleri (ÖLÇÜM)."""
    gi = GROUPS.index(group)
    dd = spec.get("tekrar", f0["dedupe_iou"])
    big = spec.get("buyuk")                      # tekrar silme: büyük kutuyu tut (eşik)
    wh = spec.get("beyaz")
    rk = spec.get("renk")                        # levha rengi eşiği
    ct = ("inner", spec["ic"]) if "ic" in spec else ("outer", spec["dis"]) if "dis" in spec else None
    ic_rk = spec.get("ic_renk")                  # iç içe A (oran), sadece rengi ic_esik'in altındaki iç kutular
    ic_esik = spec.get("ic_esik")                # iç içe renk eşiği (renk filtresi UYGULAMADAN; uygulanırsa o kutular zaten gider)
    need_color = rk is not None or ic_esik is not None

    def factory(key):
        base_fn = size_dedupe_variant(big, "buyuk", f0)(key) if big else mask_fn(key, f0, dd)
        if wh:
            white_for_set(key, all_defs)
            wr, tmw = WHITE_CACHE[(key, int(wh[0]), int(wh[1]))]
        if need_color:
            white_for_set(key, all_defs)
            cr, tmc = WHITE_CACHE[(key, "renk")]

        def fn(start, cand, area):
            keep = base_fn(start, cand, area)
            times = np.zeros(len(start) - 1)
            if wh:
                times += tmw
                keep = keep & ~((cand[:, 0] == gi) & (wr < wh[2]))
            if need_color:
                times += tmc
            if rk is not None:
                keep = keep & ~((cand[:, 0] == gi) & (cr < rk))
            if ct or ic_rk is not None:
                mode, ratio = ct if ct else ("inner", ic_rk)
                out = keep.copy()
                for i in range(len(start) - 1):
                    s, e = start[i], start[i + 1]
                    if keep[s:e].sum() > 1:
                        t0 = time.perf_counter()
                        rm = contain_remove(cand[s:e, 1:], cand[s:e, 0], keep[s:e], ratio, mode)
                        if ic_rk is not None:
                            rm &= cr[s:e] < ic_esik
                        times[i] += (time.perf_counter() - t0) * 1000
                        out[s:e] &= ~rm
                keep = out
            fn.times = times
            return keep
        return fn
    return factory


def parse_combo(text):
    """'ad:tekrar=0.9;beyaz=40,90,0.005;ic=0.5' -> (ad, spec)."""
    name, body = text.split(":", 1)
    spec = {}
    for part in body.split(";"):
        k, v = part.split("=")
        spec[k] = tuple(float(x) for x in v.split(",")) if k == "beyaz" else float(v)
    return name, spec


def size_dedupe_variant(thr, prefer, f0):
    """option-loss seçeneği: grup içi tekrar silme, örtüşenlerden (IoU >= thr) prefer='buyuk' büyük kutuyu,
    'kucuk' küçük kutuyu tutar (şimdiki kural sırada önce geleni tutar). Diğer filtreler bugünkü gibi."""
    def factory(key):
        pre_fn = mask_fn(key, f0, None)

        def fn(start, cand, area):
            keep = pre_fn(start, cand, area)
            out = keep.copy()
            for i in range(len(start) - 1):
                s, e = start[i], start[i + 1]
                for gi in range(len(GROUPS)):
                    ii = np.where(keep[s:e] & (cand[s:e, 0] == gi))[0] + s
                    if len(ii) < 2:
                        continue
                    b = cand[ii, 1:].astype(np.float64)
                    ar = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                    order = np.argsort(-ar if prefer == "buyuk" else ar, kind="stable")
                    out[ii[order]] = dedupe_mask(b[order], thr)
            return out
        return fn
    return factory


def option_loss(set_keys, variants, top_share, show_val):
    """Aday azaltma seçeneklerinin kaybı ve kazancı, KAYIT üzerinde (verify ile detect()'e eşit olduğu kanıtlı),
    BÜTÜN karelerde, görünüm görünüm. Her seçenek bugünkü ayarla (taban) karşılaştırılır:
    kaybolan / kazanılan görünüm, oturumda hiç bulunamayan levha, iki tarafta bulunanlarda IoU değişimi,
    karede aday (test levhası olmayan karelerde; ortalama ve en kalabalık top_share), beklenen kazanç (HESAP).
    Keşifte sadece train gösterilir; val yalnızca seçimden sonra show_val ile.
    variants: [(ad, set_key -> keep_fn(start, cand, area))]."""
    f0 = load_config()["filters"]
    parts = ["train", "val"] if show_val else ["train"]
    total = {v: {p: [0, 0, 0, 0, set(), set()] for p in parts} for v, _ in variants}   # sayılan, önce, kaybolan, kazanılan, oturum önce, oturum sonra
    cand_tot = {v: [0.0, 0.0, 0.0, 0.0] for v, _ in variants}                            # ort önce, ort sonra, kalabalık önce, kalabalık sonra (set ortalamalarının toplamı)
    cost_tot = {v: [0.0, 0.0] for v, _ in variants}                                      # seçeneğin kendi süresi (ms): ort, kalabalık (ÖLÇÜM)
    iou_tot = {v: [] for v, _ in variants}
    for set_key in set_keys:
        start, cand, area, by_frame, names = load_set(set_key)
        base = mask_fn(set_key, f0, f0["dedupe_iou"])(start, cand, area)
        sign_frames = [i for i, g in enumerate(by_frame) if counted(g, [PART_NO[p] for p in parts]).any()]
        keys = sign_keys(set_key, sign_frames, by_frame)
        clean = [i for i, g in enumerate(by_frame) if not (g[:, 1] == 2).any()]
        n_base = np.array([int(base[start[i]:start[i + 1]].sum()) for i in clean])
        top = np.array(clean)[n_base >= np.quantile(n_base, 1 - top_share)]
        print(f"\n{set_key}: {len(by_frame)} kare, levhalı (sayılan {'+'.join(parts)}) {len(sign_frames)}, "
              f"test levhasız {len(clean)}, en kalabalık %{top_share * 100:.0f}: {len(top)} kare", flush=True)
        for vname, fn in variants:
            kfn = fn(set_key)
            keep = kfn(start, cand, area)
            if hasattr(kfn, "times"):
                cost_tot[vname][0] += float(np.mean(kfn.times[clean]))
                cost_tot[vname][1] += float(np.mean(kfn.times[top]))
            per_set = {}
            for p in parts:
                pn = PART_NO[p]
                n_cnt = n_bef = n_lost = n_gain = 0
                ses_b, ses_a = set(), set()
                lost = []
                for i in sign_frames:
                    g = by_frame[i]
                    idx = np.where(counted(g, [pn]))[0]
                    if not len(idx):
                        continue
                    s_, e_ = start[i], start[i + 1]
                    gt = g[idx, 3:7].tolist()
                    ma = {gi: v for gi, _, v in match_boxes(gt, cand[s_:e_][base[s_:e_], 1:].tolist(), RULE["match_iou"])[3]}
                    mb = {gi: v for gi, _, v in match_boxes(gt, cand[s_:e_][keep[s_:e_], 1:].tolist(), RULE["match_iou"])[3]}
                    n_cnt += len(gt); n_bef += len(ma)
                    n_lost += len(set(ma) - set(mb)); n_gain += len(set(mb) - set(ma))
                    iou_tot[vname] += [[float(ma[j]), float(mb[j])] for j in set(ma) & set(mb)]
                    for j in idx[list(ma)]:
                        ses_b.add(keys[i][j])
                    for j in idx[list(mb)]:
                        ses_a.add(keys[i][j])
                    lost += [f"{keys[i][idx[j]][0]} {names[int(g[idx[j], 2])]}" for j in set(ma) - set(mb)]
                tt = total[vname][p]
                tt[0] += n_cnt; tt[1] += n_bef; tt[2] += n_lost; tt[3] += n_gain
                tt[4] |= {(set_key,) + k for k in ses_b}; tt[5] |= {(set_key,) + k for k in ses_a}
                per_set[p] = (n_lost, n_gain, n_bef, n_cnt, len(ses_b - ses_a), lost)
            c_b = n_base.mean(); c_a = np.mean([keep[start[i]:start[i + 1]].sum() for i in clean])
            t_b = np.mean([base[start[i]:start[i + 1]].sum() for i in top])
            t_a = np.mean([keep[start[i]:start[i + 1]].sum() for i in top])
            ct = cand_tot[vname]; ct[0] += c_b; ct[1] += c_a; ct[2] += t_b; ct[3] += t_a
            cells = "  ".join(f"{p}: -{v[0]} +{v[1]} ({v[2]}/{v[3]}), oturumda kaybolan {v[4]}" for p, v in per_set.items())
            print(f"  {vname:14s} aday {c_b:6.1f} -> {c_a:6.1f}  kalabalık {t_b:6.1f} -> {t_a:6.1f}   {cells}", flush=True)
            for p, v in per_set.items():
                for x in v[5][:5]:
                    print(f"      kaybolan ({p}): {x}")
    n = len(set_keys)
    print(f"\nÖZET ({n} set; kayıp/kazanç görünüm görünüm, bütün kareler; kazanç ms = aday farkı x {MS_PER_CAND} ms, HESAP; "
          f"maliyet = seçeneğin kendi süresi, ÖLÇÜM; net = kazanç - maliyet)")
    print(f"  {'seçenek':14s} {'aday ort':>15s} {'kalabalık':>15s} {'kazanç ms (ort/kalab.)':>23s} {'maliyet ms':>12s} {'net ms':>12s}   " +
          "   ".join(f"{p}: kaybolan / kazanılan / oturumda kaybolan" for p in parts))
    for vname, _ in variants:
        ct = [x / n for x in cand_tot[vname]]
        io = np.array(iou_tot[vname]) if iou_tot[vname] else np.zeros((0, 2))
        cells = "   ".join(f"{p}: {tt[2]:4d} / {tt[3]:4d} / {len(tt[4] - tt[5]):3d}  (bulunan {tt[1]}/{tt[0]})"
                           for p, tt in total[vname].items())
        co = [x / n for x in cost_tot[vname]]
        g_a, g_t = (ct[0] - ct[1]) * MS_PER_CAND, (ct[2] - ct[3]) * MS_PER_CAND
        print(f"  {vname:14s} {ct[0]:6.1f} -> {ct[1]:6.1f} {ct[2]:6.1f} -> {ct[3]:6.1f} "
              f"{g_a:9.1f} / {g_t:4.1f}       {co[0]:4.2f} / {co[1]:4.2f}  {g_a - co[0]:5.1f} / {g_t - co[1]:4.1f}   {cells}")
        if len(io):
            d = io[:, 1] - io[:, 0]
            print(f"  {'':14s} iki tarafta bulunan {len(io)} görünüm: IoU ort {io[:, 0].mean():.3f} -> {io[:, 1].mean():.3f}, "
                  f"0,05'ten fazla düşen {int((d < -0.05).sum())}")


VARIANT_DIR = Path("experiments/results/detection/variant_loss")


def mser_variant(cfg, spec):
    """'delta,min_area,max_area,scale[,band]' -> MSER ayarı. 5. değer 1 ise karma MSER (JSON'daki full_band açık)."""
    v = spec.split(",")
    m = copy.deepcopy(cfg["hiz_30_candidates"]["mser"])
    m.update(zip(("delta", "min_area", "max_area", "scale"), map(float, v[:4])))
    m.setdefault("full_band", {"enabled": False})
    m["full_band"] = dict(m["full_band"], enabled=len(v) > 4 and v[4] == "1")
    return m


def variant_loss(set_key, name, mser, max_frames=None):
    """Bir ayar seçeneğinin levha kaybı: içinde sayılan train ya da val levhası olan karelerde gerçek detect()
    (seçenekle) bugünkü kayıtla (bugünkü JSON; verify ile detect()'e eşit olduğu kanıtlı) görünüm görünüm
    karşılaştırılır. Train ve val AYRI raporlanır; test levhaları sayılmaz. Sonuç VARIANT_DIR/<ad>_<set>.json."""
    cfg = copy.deepcopy(load_config())
    if mser:
        cfg["hiz_30_candidates"]["mser"] = mser_variant(cfg, mser)
    f0 = load_config()["filters"]
    d = np.load(CACHE_DIR / f"{set_key}.npz")
    start, cand, area, by_frame, names = load_set(set_key)
    keep = mask_fn(set_key, f0, f0["dedupe_iou"])(start, cand, area)
    frames = [i for i, g in enumerate(by_frame) if counted(g, [0, 1]).any()][:max_frames]
    res = {p: {"sayılan": 0, "önce": 0, "sonra": 0, "kaybolan": 0, "kazanılan": 0} for p in PART_NO}
    lost, gained, kept_iou = [], [], []          # kept_iou: iki tarafta da bulunan görünümlerde [IoU önce, IoU sonra]
    n_cand = [0, 0]
    t0 = time.time()
    for n, i in enumerate(frames, 1):
        g = by_frame[i]
        sess, stem = str(d["frames"][i]).split("/")
        boxes = detect(read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR), cfg)
        s_, e_ = start[i], start[i + 1]
        base_boxes = cand[s_:e_][keep[s_:e_], 1:].tolist()
        for part, pn in PART_NO.items():
            idx = np.where(counted(g, [pn]))[0]
            if not len(idx):
                continue
            gt = g[idx, 3:7].tolist()
            ma = {gi: v for gi, _, v in match_boxes(gt, base_boxes, RULE["match_iou"])[3]}
            mb = {gi: v for gi, _, v in match_boxes(gt, boxes, RULE["match_iou"])[3]}
            a, b = set(ma), set(mb)
            kept_iou += [[float(ma[j]), float(mb[j])] for j in a & b]
            r = res[part]
            r["sayılan"] += len(gt); r["önce"] += len(a); r["sonra"] += len(b)
            r["kaybolan"] += len(a - b); r["kazanılan"] += len(b - a)
            lost += [{"parça": part, "kare": f"{sess}/{stem}", "sınıf": names[int(g[idx[j], 2])],
                      "kutu": [round(float(v), 1) for v in gt[j]]} for j in sorted(a - b)]
            gained += [{"parça": part, "kare": f"{sess}/{stem}", "sınıf": names[int(g[idx[j], 2])],
                        "kutu": [round(float(v), 1) for v in gt[j]]} for j in sorted(b - a)]
        n_cand[0] += len(base_boxes)
        n_cand[1] += len(boxes)
        if n % 200 == 0:
            print(f"  {set_key} {name}: {n}/{len(frames)} kare  {time.time() - t0:.0f} sn", flush=True)
    VARIANT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"ad": name, "set": set_key, "mser": cfg["hiz_30_candidates"]["mser"], "kare": len(frames),
           "sonuç": res, "kaybolanlar": lost, "kazanılanlar": gained,
           "iki_tarafta_bulunan_iou": kept_iou, "aday_toplam_önce_sonra": n_cand}
    (VARIANT_DIR / f"{name}_{set_key}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{set_key} {name}: " + " | ".join(f"{p} kaybolan {r['kaybolan']} kazanılan {r['kazanılan']} ({r['önce']}/{r['sayılan']})"
                                             for p, r in res.items()), flush=True)


def variant_summary():
    """variant-loss sonuçlarının tablosu: seçenek başına train ve val kaybı (6 set)."""
    rows = {}
    for f in sorted(VARIANT_DIR.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.setdefault(r["ad"], {})[r["set"]] = r
    print(f"\n{'seçenek':10s} {'set':>4s} {'train kaybolan':>15s} {'train kazanılan':>16s} {'val kaybolan':>13s} {'val kazanılan':>14s}")
    for name, by in rows.items():
        t = {p: [sum(by[k]["sonuç"][p][x] for k in by) for x in ("kaybolan", "kazanılan")] for p in PART_NO}
        print(f"{name:10s} {len(by):4d} {t['train'][0]:15d} {t['train'][1]:16d} {t['val'][0]:13d} {t['val'][1]:14d}")
        for k in sorted(by):
            r = by[k]["sonuç"]
            print(f"   {k:18s} train -{r['train']['kaybolan']} +{r['train']['kazanılan']}   val -{r['val']['kaybolan']} +{r['val']['kazanılan']}")


# ---------------------------------------------------------------- doğrulama
def verify(set_keys, n_spread, n_crowded):
    """Kayıt üzerindeki hesap (bütün tabloların kaynağı) = gerçek karede detect() mı?
    Her setten n_spread kare (aralıklı) + en kalabalık n_crowded kare. En kalabalık karelerde
    filtrelerin süresi de ölçülür. JSON'daki filtre ya da detect.py değişince yeniden çalıştırılır."""
    cfg = load_config()
    f = cfg["filters"]
    same = total = 0
    crowded = []
    for key in set_keys:
        d = np.load(CACHE_DIR / f"{key}.npz")
        start, cand, area = d["start"], d["cand"], d["area"]
        if int(d["min_side"]) != f["min_side"]:
            raise SystemExit(f"Kayıt min_side {int(d['min_side'])} ile alınmış, JSON'da {f['min_side']}: kaydı yenileyin.")
        if roi_key(json.loads(str(d["roi"])) if "roi" in d else None) != roi_key(cfg["preprocess"]["roi"]):
            raise SystemExit(f"{key}: kayıttaki ROI JSON'dakiyle aynı değil: doğru kayıt klasörünü verin (--cache-dir).")
        keep = mask_fn(key, f, f["dedupe_iou"])(start, cand, area)
        counts = np.diff(start)
        top = list(np.argsort(counts)[-n_crowded:]) if n_crowded else []
        for i in list(np.linspace(0, len(counts) - 1, n_spread).astype(int)) + top:
            sess, stem = str(d["frames"][i]).split("/")
            img = read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR)
            s, e = start[i], start[i + 1]
            expected = sorted(map(tuple, cand[s:e][keep[s:e], 1:].tolist()))
            got = sorted(map(tuple, detect(img, cfg)))
            same += expected == got
            total += 1
            if expected != got:
                print(f"  FARKLI: {key} {sess}/{stem}  kayıt {len(expected)}  detect {len(got)}")
            if i in top:
                g = generate_candidates(img, cfg)
                t0 = time.perf_counter()
                for _ in range(3):
                    apply_filters(g, cfg, img.shape)
                crowded.append((key, int(counts[i]), (time.perf_counter() - t0) / 3 * 1000, len(got)))
        print(f"  {key} tamam", flush=True)
    print(f"\nAYNI: {same}/{total} kare  (kayıt üzerindeki hesap = gerçek karede detect())")
    if crowded:
        print("En kalabalık kareler: set, filtre öncesi aday (min_side sonrası), filtre süresi (ms), kalan aday")
        for key, n, ms, k in sorted(crowded, key=lambda r: -r[1]):
            print(f"  {key:18s} {n:6d}   {ms:6.1f} ms   {k:5d}")
    return same == total


REDUCTION_COMBOS = {"1": ("dedupe_larger", "sign_color"),
                    "2": ("dedupe_larger", "sign_color", "containment"),
                    "3": ("dedupe_larger",)}


def verify_options(set_keys, n_spread, n_crowded):
    """Aday azaltma anahtarları (detect.py h-j) AÇIKKEN gerçek karede detect() = ölçümdeki kural mı?
    Ölçülen ve val'de kontrol edilen üç birleşim (REDUCTION_COMBOS). Beklenen sonuç kayıttan ve bu betiğin
    KENDİ fonksiyonlarıyla (size_dedupe_variant, sign_mask, contain_remove; option-loss'un kullandıkları)
    hesaplanır, detect.py'nin yeni kodu kullanılmaz: iki ayrı uygulama karşılaştırılır.
    Kareler verify ile aynı: her setten n_spread aralıklı + en kalabalık n_crowded."""
    cfg0 = load_config()
    f0 = cfg0["filters"]
    gi30 = GROUPS.index("hiz_30")
    same = total = 0
    for name, keys in REDUCTION_COMBOS.items():
        cfg = copy.deepcopy(cfg0)
        for k in keys:
            cfg["filters"][k]["enabled"] = True
        fl = cfg["filters"]
        if fl["sign_color"]["groups"] != ["hiz_30"] or list(fl["sign_color"]["white"]) != [40, 90]:
            raise SystemExit("verify-options ölçülen renk tanımını (30 grubu, beyaz 40,90) bekliyor.")
        n_same = n_total = n_boxes = n_today = 0
        for key in set_keys:
            d = np.load(CACHE_DIR / f"{key}.npz")
            start, cand, area = d["start"], d["cand"], d["area"]
            if int(d["min_side"]) != f0["min_side"]:
                raise SystemExit(f"Kayıt min_side {int(d['min_side'])} ile alınmış, JSON'da {f0['min_side']}: kaydı yenileyin.")
            if roi_key(json.loads(str(d["roi"])) if "roi" in d else None) != roi_key(cfg0["preprocess"]["roi"]):
                raise SystemExit(f"{key}: kayıttaki ROI JSON'dakiyle aynı değil: doğru kayıt klasörünü verin (--cache-dir).")
            today = mask_fn(key, f0, f0["dedupe_iou"])(start, cand, area)
            base = size_dedupe_variant(fl["dedupe_larger"]["iou"], "buyuk", f0)(key)(start, cand, area)
            counts = np.diff(start)
            top = list(np.argsort(counts)[-n_crowded:]) if n_crowded else []
            for i in list(np.linspace(0, len(counts) - 1, n_spread).astype(int)) + top:
                sess, stem = str(d["frames"][i]).split("/")
                img = read_image(RAW_DIR / sess / "rgb" / f"{stem}.jpg", cv2.IMREAD_COLOR)
                s, e = start[i], start[i + 1]
                b, g = cand[s:e, 1:], cand[s:e, 0]
                keep = base[s:e].copy()
                if "sign_color" in keys:
                    hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
                    rx1, ry1, rx2, ry2 = roi_bounds(hsv_full.shape, cfg0["preprocess"]["roi"])
                    hsv = hsv_full[ry1:ry2, rx1:rx2]
                    bb = b.astype(np.int64) - np.array([rx1, ry1, rx1, ry1])
                    h, w = hsv.shape[:2]
                    x1, y1 = np.clip(bb[:, 0], 0, w), np.clip(bb[:, 1], 0, h)
                    x2, y2 = np.clip(bb[:, 2], 0, w), np.clip(bb[:, 3], 0, h)
                    ii = cv2.integral(sign_mask(hsv, ("renk",), cfg0).astype(np.uint8))
                    r = (ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]) / np.maximum((x2 - x1) * (y2 - y1), 1)
                    keep &= ~((g == gi30) & (r < fl["sign_color"]["min_ratio"]))
                if "containment" in keys and keep.sum() > 1:
                    keep &= ~contain_remove(b, g, keep, fl["containment"]["ratio"], "inner")
                expected = sorted(map(tuple, b[keep].tolist()))
                got = sorted(map(tuple, detect(img, cfg)))
                n_same += expected == got
                n_total += 1
                n_boxes += len(expected)
                n_today += int(today[s:e].sum())
                if expected != got:
                    print(f"  FARKLI: birleşim {name} {key} {sess}/{stem}  ölçüm {len(expected)}  detect {len(got)}")
        print(f"  birleşim {name} ({' + '.join(keys)}): {n_same}/{n_total} kare aynı  "
              f"(bu karelerde aday: bugünkü ayar {n_today} -> birleşim {n_boxes})", flush=True)
        same += n_same
        total += n_total
    print(f"\nAYNI: {same}/{total} kare  (anahtarlar açıkken gerçek detect() = ölçümdeki kural)")
    return same == total


def main(argv=None):
    global CACHE_DIR                                   # --cache-dir ile değişir (bütün komutlar bunu kullanır)
    p = argparse.ArgumentParser(description="Aday filtreleri: kayıt, etiketler, puanlama, istatistik, filtreler")
    p.add_argument("--min-side", type=float, default=RULE["min_side"],
                   help="değerlendirme: sayılan levhanın en küçük kısa kenarı (eval_detection ile aynı)")
    p.add_argument("--cache-dir", default=str(CACHE_DIR),
                   help="aday kaydı klasörü (ör. ROI'li kayıt için ayrı klasör)")
    p.add_argument("--match-iou", type=float, default=RULE["match_iou"],
                   help="değerlendirme: eşleşme için IoU eşiği (eval_detection ile aynı)")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache", help="bir setin adaylarını kaydet")
    c.add_argument("--weather", required=True)
    c.add_argument("--blur", type=float, required=True)
    c.add_argument("--max-sessions", type=int, default=None, help="deneme için ilk N oturum")
    c.add_argument("--roi", type=float, nargs=4, default=None, metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                   help="JSON'daki yerine bu ROI ile kaydet (karenin oranı)")
    lb = sub.add_parser("labels", help="kayıttaki karelerin etiketlerini bir kez kaydet")
    lb.add_argument("--sets", nargs="+", default=None)
    s = sub.add_parser("score", help="kayıtlı adayları puanla (sadece kayıttaki min_side)")
    s.add_argument("--part", default="trainval", choices=["train", "val", "trainval"])
    s.add_argument("--sets", nargs="+", default=None, help="ör. ClearNoon_b0 (varsayılan: hepsi)")
    st = sub.add_parser("stats", help="levha adaylarının ölçüleri ve levha olmayanlarla karşılaştırma")
    st.add_argument("--sets", nargs="+", default=None)
    st.add_argument("--margin", type=float, default=0.20)
    st.add_argument("--out", default=str(CACHE_DIR / "sign_candidate_props.csv"))
    fl = sub.add_parser("filters", help="4d: filtreleri adım adım dene (check: train->val, final: train+val)")
    fl.add_argument("--sets", nargs="+", default=None)
    fl.add_argument("--margin", type=float, default=0.20)
    fl.add_argument("--dedupe-iou", type=float, nargs="+", default=[0.97],
                    help="ilk değer JSON'a yazılır; diğerleri sadece karşılaştırma için")
    fl.add_argument("--stage", choices=["check", "final"], default="check")
    fl.add_argument("--write-config", action="store_true", help="final eşikleri JSON'a yaz")
    po = sub.add_parser("position", help="konum filtresi: tek bant + tek oran (check: c seçimi + val; final: yaz)")
    po.add_argument("--sets", nargs="+", default=None)
    po.add_argument("--margin", type=float, default=0.20)
    po.add_argument("--stage", choices=["check", "final"], default="check")
    po.add_argument("--cs", type=float, nargs="+", default=[0, 10, 20, 30, 50, 80, 120],
                    help="check: denenecek c değerleri")
    po.add_argument("--c", type=float, default=None, help="final: check'te seçilen c")
    po.add_argument("--write-config", action="store_true", help="final: kayıp 0 ise JSON'a yaz")
    op = sub.add_parser("options", help="kayıplı seçenekler tablosu (tekrar 0,95, min_side 24/28), sadece ölçüm")
    op.add_argument("--sets", nargs="+", default=None)
    ro = sub.add_parser("roi", help="gökyüzü kırpma: kesim çizgileri etiketlerden (check: train + val kontrolü)")
    ro.add_argument("--sets", nargs="+", default=None)
    ro.add_argument("--stage", choices=["check", "final"], default="check")
    ro.add_argument("--margin", type=float, default=0.20)
    ro.add_argument("--shift", type=float, default=40, help="yokuş payı (piksel), konum filtresiyle aynı")
    cu = sub.add_parser("current", help="bugünkü JSON filtreleriyle kayıttaki adayların puanı")
    cu.add_argument("--sets", nargs="+", default=None)
    sp = sub.add_parser("speed", help="ROI seçeneklerinin detect() süresi, aynı karelerde ve aynı programda")
    sp.add_argument("--set", default="ClearNoon_b0")
    sp.add_argument("--step", type=int, default=10)
    sp.add_argument("--rois", nargs="+", default=[], help="AD:x_min,x_max,y_min,y_max (ör. A:0,1,0.216667,1)")
    sp.add_argument("--parallel-ab", action="store_true", help="aday üretimi seri / paralel karşılaştırması")
    sp.add_argument("--msers", nargs="+", default=[], help="MSER seçenekleri AD:delta,min_area,max_area,scale")
    sp.add_argument("--options", action="store_true", help="aday azaltma anahtarları: kapalı / 1 / 2 / 3")
    pa = sub.add_parser("parts", help="detect() parçalarının süresi + iş parçacıklarıyla aday üretimi denemesi")
    pa.add_argument("--set", default="ClearNoon_b0")
    pa.add_argument("--step", type=int, default=10)
    jt = sub.add_parser("job-times", help="detect()'in aday işlerinin süresi ve kutu sayısı, oturum bazında")
    jt.add_argument("--sets", nargs="+", default=["ClearNoon_b0"])
    jt.add_argument("--step", type=int, default=10)
    jt.add_argument("--top", type=int, default=8, help="en yavaş / en hızlı kaç oturum gösterilsin")
    cc = sub.add_parser("candidate-counts", help="filtreden sonra adaylar: grup/iş dağılımı, tekrar silme eşikleri")
    cc.add_argument("--sets", nargs="+", default=None, help="boşsa 6 set")
    cc.add_argument("--step", type=int, default=10)
    cc.add_argument("--top-share", type=float, default=0.1, help="en kalabalık karelerin payı")
    cc.add_argument("--show-val", action="store_true", help="val levhalarını da göster (SADECE seçimden sonra, son kontrol)")
    wd = sub.add_parser("white-dist", help="kutu içi beyazlık dağılımı: levhalar ve levha olmayan adaylar (sadece train)")
    wd.add_argument("--sets", nargs="+", default=None, help="boşsa 6 set")
    wd.add_argument("--step", type=int, default=10)
    wd.add_argument("--defs", nargs="+", default=["20,100", "40,90"], help="beyaz tanımları s_max,v_min")
    ol = sub.add_parser("option-loss", help="aday azaltma seçeneklerinin kaybı/kazancı (kayıt üzerinde, bütün kareler)")
    ol.add_argument("--sets", nargs="+", default=None, help="boşsa 6 set")
    ol.add_argument("--dedupe-ious", nargs="+", type=float, default=[], help="grup içi tekrar eşiği seçenekleri")
    ol.add_argument("--inner", nargs="+", type=float, default=[], help="iç içe: içteki küçüğü at, oran seçenekleri (0 = hepsi)")
    ol.add_argument("--outer", nargs="+", type=float, default=[], help="iç içe: dıştaki büyüğü at, oran seçenekleri (0 = hepsi)")
    ol.add_argument("--white", nargs="+", default=[], help="beyazlık seçenekleri s_max,v_min,eşik (ör. 40,90,0.005)")
    ol.add_argument("--white-group", default="hiz_30", help="beyazlık filtresinin uygulandığı grup")
    ol.add_argument("--color", nargs="+", type=float, default=[], help="levha rengi oranı eşikleri (30 grubu)")
    ol.add_argument("--keep-larger", nargs="+", type=float, default=[], help="tekrar silme: büyük kutuyu tut, eşikler")
    ol.add_argument("--keep-smaller", nargs="+", type=float, default=[], help="tekrar silme: küçük kutuyu tut, eşikler")
    ol.add_argument("--combo", nargs="+", default=[], help="birleşim: ad:tekrar=0.9;beyaz=40,90,0.005;ic=0.5 (ya da dis=0)")
    ol.add_argument("--top-share", type=float, default=0.1)
    ol.add_argument("--show-val", action="store_true", help="val'i de göster (SADECE seçimden sonra, son kontrol)")
    vl = sub.add_parser("variant-loss", help="bir ayar seçeneğinin levha kaybı (train ve val ayrı)")
    vl.add_argument("--set", required=True)
    vl.add_argument("--name", required=True)
    vl.add_argument("--mser", default=None, help="delta,min_area,max_area,scale")
    vl.add_argument("--max-frames", type=int, default=None, help="deneme için ilk N kare")
    sub.add_parser("variant-summary", help="variant-loss sonuçlarının tablosu")
    vf = sub.add_parser("verify", help="kayıt üzerindeki hesap = gerçek karede detect() mı? (+ en kalabalık karelerde süre)")
    vf.add_argument("--sets", nargs="+", default=None)
    vf.add_argument("--spread", type=int, default=12, help="set başına aralıklı kare sayısı")
    vf.add_argument("--crowded", type=int, default=2, help="set başına en kalabalık kare sayısı")
    vo = sub.add_parser("verify-options", help="aday azaltma anahtarları açıkken detect() = ölçümdeki kural mı? (3 birleşim)")
    vo.add_argument("--sets", nargs="+", default=None)
    vo.add_argument("--spread", type=int, default=12, help="set başına aralıklı kare sayısı")
    vo.add_argument("--crowded", type=int, default=2, help="set başına en kalabalık kare sayısı")
    a = p.parse_args(argv)
    RULE["min_side"], RULE["match_iou"] = a.min_side, a.match_iou
    CACHE_DIR = Path(a.cache_dir)
    if a.cmd == "cache":
        cache(a.weather, a.blur, a.max_sessions, a.roi)
    elif a.cmd == "labels":
        for k in a.sets or all_sets():
            cache_labels(k)
    elif a.cmd == "score":
        parts = ["train", "val"] if a.part == "trainval" else [a.part]
        print(f"parça: {a.part}   (bulunan / sayılan görünüm; karede ort. aday: test levhasız karelerde)")
        for k in a.sets or all_sets():
            tp, total, mc, n = score_mask(k, lambda st_, c_, ar_: np.ones(len(c_), bool), parts)
            print(f"  {k:18s} {tp:5d} / {total:5d}   kaçan {total - tp:4d}   karede aday {mc:7.1f} ({n} kare)")
    elif a.cmd == "stats":
        stats(a.sets or all_sets(), a.margin, a.out)
    elif a.cmd == "filters":
        if a.write_config and a.stage != "final":
            p.error("--write-config sadece --stage final ile kullanılır")
        run_filters(a.sets or all_sets(), a.margin, a.dedupe_iou, a.stage, a.write_config)
    elif a.cmd == "position":
        if a.stage == "final" and a.c is None:
            p.error("final için --c gerekli (check'te seçilen)")
        if a.write_config and a.stage != "final":
            p.error("--write-config sadece --stage final ile kullanılır")
        run_position(a.sets or all_sets(), a.stage, a.cs, a.c, a.margin, a.write_config)
    elif a.cmd == "options":
        run_options(a.sets or all_sets())
    elif a.cmd == "roi":
        run_roi(a.sets or all_sets(), a.stage, a.margin, a.shift)
    elif a.cmd == "current":
        run_current(a.sets or all_sets())
    elif a.cmd == "speed":
        speed(a.set, a.step, a.rois, a.parallel_ab, a.msers, a.options)
    elif a.cmd == "parts":
        part_times(a.set, a.step)
    elif a.cmd == "job-times":
        job_times(a.sets, a.step, a.top)
    elif a.cmd == "candidate-counts":
        candidate_counts(a.sets or all_sets(), a.step, a.top_share, a.show_val)
    elif a.cmd == "white-dist":
        white_dist(a.sets or all_sets(), a.step,
                   [("renk",) if s == "renk" else tuple(int(x) for x in s.split(",")) for s in a.defs])
    elif a.cmd == "option-loss":
        f0 = load_config()["filters"]
        variants = [(f"tekrar_{v:g}", (lambda v: lambda key: mask_fn(key, f0, v))(v)) for v in a.dedupe_ious]
        variants += [(f"A_ic_{'hepsi' if r == 0 else f'{r:g}'}", contain_variant(r, "inner", f0)) for r in a.inner]
        variants += [(f"B_dis_{'hepsi' if r == 0 else f'{r:g}'}", contain_variant(r, "outer", f0)) for r in a.outer]
        wspecs = [tuple(float(x) for x in s.split(",")) for s in a.white]
        combos = [parse_combo(c) for c in a.combo]
        all_defs = sorted({(int(s), int(v)) for s, v, _ in wspecs} |
                          {(int(sp["beyaz"][0]), int(sp["beyaz"][1])) for _, sp in combos if "beyaz" in sp})
        if a.color or any("renk" in sp or "ic_esik" in sp for _, sp in combos):
            all_defs = all_defs + [("renk",)]
        variants += [(f"beyaz_{int(s)}_{int(v)}_{th:g}", white_variant(int(s), int(v), th, a.white_group, f0, all_defs))
                     for s, v, th in wspecs]
        variants += [(name, combo_variant(sp, f0, all_defs, a.white_group)) for name, sp in combos]
        variants += [(f"renk_{th:g}", white_variant("renk", None, th, a.white_group, f0, all_defs)) for th in a.color]
        variants += [(f"tekrar_buyuk_{v:g}", size_dedupe_variant(v, "buyuk", f0)) for v in a.keep_larger]
        variants += [(f"tekrar_kucuk_{v:g}", size_dedupe_variant(v, "kucuk", f0)) for v in a.keep_smaller]
        option_loss(a.sets or all_sets(), variants, a.top_share, a.show_val)
    elif a.cmd == "variant-loss":
        variant_loss(a.set, a.name, a.mser, a.max_frames)
    elif a.cmd == "variant-summary":
        variant_summary()
    elif a.cmd == "verify":
        if not verify(a.sets or all_sets(), a.spread, a.crowded):
            sys.exit(1)
    elif a.cmd == "verify-options":
        if not verify_options(a.sets or all_sets(), a.spread, a.crowded):
            sys.exit(1)


if __name__ == "__main__":
    main()
