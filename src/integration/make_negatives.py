"""Sınıf 0 ("levha değil") örnekleri üretir: tespitin levha OLMAYAN adaylarından.

Mantık:
  1) Ayrımın bir parçası seçilir (--part train | val; test ASLA).
  2) Sadece "temiz" kareler kullanılır: içinde en az bir levha var ve görünen bütün
     levhalar o parçaya ait (başka parçanın levhası görünen kare atlanır → sızıntı olmaz).
     Levhasız kareler hiçbir parçaya ait olmadığı için kullanılmaz.
  3) Karede tespit çalıştırılır. Hiçbir etiketli levhaya değmeyen adaylar
     (örtüşme <= --max-overlap) "levha değil" adayıdır.
  4) Bunlardan kare başına en fazla --per-frame tane rastgele seçilir
     (birbirinin kopyası olanlar atlanır). Bu sayı deneyle ayarlanacak bir parametredir.
     --per-group K verilirse seçim renk grubuna göre yapılır (tabakalı örnekleme): her karede
     kırmızı, mavi ve diğer gruplarından ayrı ayrı en fazla K tane. Rastgele seçimde adayların
     çoğu "diğer" (yaprak, gri yüzey) olduğu için kırmızı ve mavi nesneler (P levhası, kırmızı
     bina) neredeyse hiç seçilmez; tabakalı seçim bunları da modele gösterir.
     Renk tanımı tespitle aynı: image_processing.json eşikleri + masks.color_mask.
  5) Sonuç CSV: dataset_index ile aynı sütunlar (cls = 0), yani load_crop / build_xy
     bu satırları doğrudan okuyabilir.

Örtüşme ölçüsü: kesişim / küçük kutunun alanı. IoU yerine bu kullanılır, çünkü levhanın
içindeki küçük bir parça (ör. yaya levhasındaki beyaz üçgen) IoU'da küçük görünür ama
aslında levhanın parçasıdır; bu ölçüde 1 çıkar ve atılır.

Kullanım (repo kökünden):
  python -m src.integration.make_negatives --detector random --weather ClearNoon --blur 0
  python -m src.integration.make_negatives --detector src.image_processing.detect:detect --per-frame 5
  python -m src.integration.make_negatives --detector src.image_processing.detect:detect --per-group 3
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from src.evaluation.eval_detection import iter_sessions, load_detector
from src.feature_extraction.preprocess import read_image, write_image
from src.image_processing.config import load_config
from src.image_processing.masks import color_mask
from src.machine_learning.dataset_index import FIELDS, RAW_DIR, SPLIT_FILE, load_split

OUT_DIR = Path("experiments/results/negatives")
EXTRA_FIELDS = ["part", "source", "group"]
GROUPS = ("red", "blue", "other")


# ---------------------------------------------------------------- kutu yardımcıları
def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def overlap_min(a, b):
    """Kesişim / küçük kutunun alanı: 0 = hiç değmiyor, 1 = biri ötekinin içinde."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min(area(a), area(b))
    return ix * iy / small if small else 0.0


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = area(a) + area(b) - ix * iy
    return ix * iy / union if union else 0.0


def clip_box(b, w, h):
    return [max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))]


# ---------------------------------------------------------------- rastgele "tespit"
def random_detector(seed, n=50, side=(20, 120)):
    """Karşılaştırma için: rastgele yer ve boyutta, levhaya benzer oranlı kutular."""
    rng = random.Random(seed)

    def detect(img):
        h, w = img.shape[:2]
        out = []
        for _ in range(n):
            s = rng.uniform(*side)
            bw, bh = s * rng.uniform(0.8, 1.2), s
            x, y = rng.uniform(0, w - bw), rng.uniform(0, h - bh)
            out.append([x, y, x + bw, y + bh])
        return out
    return detect


# ---------------------------------------------------------------- kare seçimi ve örnekleme
def frame_part(signs, split):
    """Karedeki bütün levhalar aynı parçadaysa o parçayı, değilse None döner."""
    parts = {split.get(s["key"]) for s in signs}
    return parts.pop() if len(parts) == 1 and None not in parts else None


def color_group(hsv, b, cfg, min_frac):
    """Kesitteki kırmızı / mavi piksel oranına göre grup: "red", "blue" ya da "other".
    İki renk de min_frac'ın altındaysa "other"; ikisi de üstündeyse oranı büyük olan."""
    crop = hsv[b[1]:b[3], b[0]:b[2]]
    frac = {}
    for name in ("red", "blue"):
        c = cfg["color_masks"][name]
        frac[name] = color_mask(crop, c["h_ranges"], c["s_min"], c["v_min"]).mean()
    best = max(frac, key=frac.get)
    return best if frac[best] >= min_frac else "other"


def sample(pool, k, rng, taken):
    """pool'dan rastgele en fazla k kutu seçer; seçilenlerin ve taken'daki kutuların
    kopyası (IoU >= 0,5) olanları atlar."""
    rng.shuffle(pool)
    out = []
    for b in pool:
        if len(out) >= k:
            break
        if all(iou(b, c) < 0.5 for c in taken + out):
            out.append(b)
    return out


def pick_negatives(dets, signs, w, h, k, max_overlap, min_side, rng,
                   per_group=None, hsv=None, cfg=None, min_frac=0.1):
    """Levhalara değmeyen adaylardan seçer. Dönüş: ([(kutu, grup), ...], havuz büyüklüğü).
    per_group yoksa: hepsinden en fazla k tane (grup ""). Varsa: her renk grubundan
    en fazla per_group tane."""
    pool = []
    for d in dets:
        b = clip_box(d, w, h)
        if min(b[2] - b[0], b[3] - b[1]) < min_side:
            continue
        if any(overlap_min(b, s["box"]) > max_overlap for s in signs):
            continue
        pool.append(b)

    if per_group is None:
        return [(b, "") for b in sample(pool, k, rng, [])], len(pool)

    by_group = {g: [] for g in GROUPS}
    for b in pool:
        by_group[color_group(hsv, b, cfg, min_frac)].append(b)
    chosen = []
    for g in GROUPS:
        taken = [b for b, _ in chosen]
        chosen += [(b, g) for b in sample(by_group[g], per_group, rng, taken)]
    return chosen, len(pool)


def save_preview(rows, raw_dir, path, n=60, size=64, seed=0):
    """Rastgele n kesiti bir ızgarada tek resim olarak kaydeder (gözle kontrol için)."""
    rows = random.Random(seed).sample(rows, min(n, len(rows)))
    rows.sort(key=lambda r: r["group"])             # aynı gruptakiler yan yana dursun
    tiles = []
    for r in rows:
        img = read_image(Path(raw_dir) / r["image"])
        crop = img[r["y1"]:r["y2"], r["x1"]:r["x2"]]
        tiles.append(cv2.resize(crop, (size, size)))
    cols = 10
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    write_image(path, grid)


# ---------------------------------------------------------------- ana döngü
def main(argv=None):
    p = argparse.ArgumentParser(description="Sınıf 0 (levha değil) örnekleri üret")
    p.add_argument("--detector", default="random",
                   help="random | modul:fonksiyon (ör. src.image_processing.detect:detect)")
    p.add_argument("--part", default="train", choices=["train", "val"], help="test ASLA")
    p.add_argument("--weather", nargs="+", default=None)
    p.add_argument("--blur", type=float, default=None)
    p.add_argument("--step", type=int, default=5, help="her N. kare")
    p.add_argument("--per-frame", type=int, default=5, help="kare başına en fazla kaç örnek (ayarlanacak)")
    p.add_argument("--per-group", type=int, default=None,
                   help="renk grubuna göre seçim: her karede kırmızı/mavi/diğer gruplarından en fazla K")
    p.add_argument("--min-frac", type=float, default=0.1,
                   help="kesitin bu oranı kırmızı (mavi) ise kırmızı (mavi) grubuna girer")
    p.add_argument("--max-overlap", type=float, default=0.1, help="levhayla izin verilen en fazla örtüşme")
    p.add_argument("--min-side", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--tag", default=None, help="çıktı adı (varsayılan: tespit_parça)")
    p.add_argument("--preview", type=int, default=60, help="önizleme resmindeki kesit sayısı (0 = yok)")
    args = p.parse_args(argv)

    split = load_split(SPLIT_FILE)
    cfg = load_config() if args.per_group else None
    rng = random.Random(args.seed)
    if args.detector == "random":
        rnd = random_detector(args.seed)
        detect = lambda img, signs: rnd(img)
    else:
        detect = load_detector(args.detector)

    rows, n_frames, n_used, n_pool = [], 0, 0, 0
    sessions = list(iter_sessions(args.raw, args.weather, args.blur))
    how = f"her gruptan {args.per_group}" if args.per_group else f"kare başına {args.per_frame}"
    print(f"{len(sessions)} oturum, parça: {args.part}, tespit: {args.detector}, seçim: {how}")
    for i, (sess, meta) in enumerate(sessions, 1):
        print(f"  {i}/{len(sessions)} {sess.name}")
        for lf in sorted((sess / "labels").glob("*.json"))[::args.step]:
            n_frames += 1
            label = json.loads(lf.read_text(encoding="utf-8"))
            signs = label.get("signs", [])
            if not signs or frame_part(signs, split) != args.part:
                continue
            img = read_image(sess / "rgb" / f"{lf.stem}.jpg")
            if img is None:
                continue
            n_used += 1
            h, w = img.shape[:2]
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if args.per_group else None
            chosen, pool = pick_negatives(detect(img, signs), signs, w, h, args.per_frame,
                                          args.max_overlap, args.min_side, rng,
                                          args.per_group, hsv, cfg, args.min_frac)
            n_pool += pool
            for b, group in chosen:
                rows.append({
                    "session": sess.name, "image": f"{sess.name}/rgb/{lf.stem}.jpg",
                    "map": meta.get("map"), "weather": meta.get("weather"),
                    "blur": float(meta.get("motion_blur", 0)), "frame": label.get("frame"),
                    # Grup anahtarı = ROTA (harita + başlangıç noktası), oturum değil: aynı rota 6 hava
                    # setinde ayrı oturum olarak kayıtlı. Oturum anahtarı aynı arka planı farklı CV
                    # katlarına dağıtırdı (sızıntı). Rota anahtarıyla bir rotanın her havası aynı katta kalır.
                    "key": f"bg@{meta.get('map')}_{meta.get('spawn')}", "cls": 0,
                    "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3],
                    "distance": "", "cos": "", "occlusion": "", "speed": label.get("speed"),
                    "part": args.part, "source": args.detector, "group": group,
                })

    det_name = "random" if args.detector == "random" else args.detector.split(":")[0].split(".")[-1]
    k = f"g{args.per_group}" if args.per_group else f"k{args.per_frame}"
    tag = args.tag or f"{det_name}_{args.part}_{k}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{tag}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS + EXTRA_FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nTaranan kare: {n_frames}   kullanılan (temiz, {args.part}) kare: {n_used}")
    if n_used:
        print(f"Kare başına levhaya değmeyen aday: ort {n_pool / n_used:.1f}")
    print(f"Sınıf 0 örneği: {len(rows)}")
    for col in ("map", "weather", "group"):
        print(f"  {col}: {dict(Counter(r[col] for r in rows))}")
    print(f"Yazıldı: {out}")
    if args.preview and rows:
        prev = OUT_DIR / f"{tag}_preview.jpg"
        save_preview(rows, args.raw, prev, n=args.preview)
        print(f"Önizleme: {prev}")


if __name__ == "__main__":
    main()