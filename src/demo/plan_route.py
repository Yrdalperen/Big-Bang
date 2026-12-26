"""Demo rotası planlayıcı (1. adım): demoda iyi görünecek levhaları bulur ve haritada gösterir.

Neden? Otopilotun seçtiği rotalarda iki sorun gördük: (1) bazı levhalar sadece dönüşte bir
anlığına görünüyor, kameranın karşısına hiç gelmiyor; (2) otopilot paralel yollara sapıyor.
Çözüm: rotayı kendimiz kuracağız. Önce hangi levhaların "iyi" olduğunu bulmalıyız.

"İyi levha" = kayıtlı veride en az bir sürüşte araç ona düz yaklaşırken:
  - yeterince BÜYÜK göründü (kısa kenar ≥ --min-px; yaya/kasis küçük levhalar, onlara ayrı eşik)
  - yeterince UZUN göründü (art arda ≥ --min-sec saniye; dönüşte görünenler 1-2 karede kalır, elenir)

Çıktı:
  - konsolda numaralı aday listesi
  - experiments/results/demo/sign_map.png : Town15 kuşbakışı, adaylar numaralı ve sınıf renginde
  - experiments/results/demo/sign_candidates.json : numara -> levha (2. adım bunu kullanacak)
  - CARLA penceresinde her adayın üstünde numarası (uçarak bakmak için, 10 dk kalır)

Kullanım (repo kökünden, CARLA açık ve Town15 yüklüyken):
  .venv\\Scripts\\python.exe -m src.demo.plan_route
  .venv\\Scripts\\python.exe -m src.demo.plan_route --min-px 80 --min-sec 2
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import carla
import cv2
import numpy as np

from src.integration.pipeline import COLORS          # videodaki kutularla aynı renkler
from src.machine_learning.dataset_index import SINIF_ADLARI

RAW_DIR = Path("data/raw")
OUT_DIR = Path("experiments/results/demo")
SMALL_CLASSES = {4, 5}     # yaya geçidi ve kasis: plakaları küçük, ayrı piksel eşiği
FRAME_SEC = 0.5            # veri toplamada her 10 adımda (10 x 0,05 sn) bir kare kaydedildi
MAX_GAP_STEPS = 15         # iki kare arası bundan az adımsa "art arda" sayılır (10 + biraz pay)


# ---------------------------------------------------------------- veriden adaylar
def parse_key(key):
    """'dur@12.3,-45.6,2.1' -> (12.3, -45.6, 2.1)   (key, levhanın konumundan üretiliyor)"""
    return tuple(float(v) for v in key.split("@")[1].split(","))


def longest_streak(steps):
    """Art arda görünen en uzun kare dizisinin uzunluğu. steps: levhanın göründüğü adımlar (sıralı)."""
    best = run = 1
    for a, b in zip(steps, steps[1:]):
        run = run + 1 if b - a <= MAX_GAP_STEPS else 1
        best = max(best, run)
    return best


def scan_signs(raw, map_name, weather, blur):
    """Her levha için en iyi görünüşü bulur: {key: {cls, max_px, best_sec, spawns}}"""
    signs = {}
    for d in sorted(Path(raw).iterdir()):
        meta_file = d / "meta.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if (meta["map"] != map_name or meta["weather"] != weather
                or abs(meta["motion_blur"] - blur) > 1e-6):
            continue

        steps, px = defaultdict(list), defaultdict(list)     # bu oturumda levha başına
        cls_of = {}
        for f in sorted((d / "labels").glob("*.json")):
            label = json.loads(f.read_text(encoding="utf-8"))
            for s in label["signs"]:
                x1, y1, x2, y2 = s["box"]
                steps[s["key"]].append(label["step"])
                px[s["key"]].append(min(x2 - x1, y2 - y1))
                cls_of[s["key"]] = s["cls"]

        for key in steps:
            sec = longest_streak(steps[key]) * FRAME_SEC
            info = signs.setdefault(key, {"cls": cls_of[key], "max_px": 0, "best_sec": 0, "spawns": set()})
            info["max_px"] = max(info["max_px"], max(px[key]))
            info["best_sec"] = max(info["best_sec"], sec)
            info["spawns"].add(meta["spawn"])
    return signs


def pick_candidates(signs, min_px, min_px_small, min_sec):
    """Eşikleri geçenler, sınıfa göre gruplu ve her sınıfta en iyiden kötüye sıralı."""
    good = [(key, s) for key, s in signs.items()
            if s["max_px"] >= (min_px_small if s["cls"] in SMALL_CLASSES else min_px)
            and s["best_sec"] >= min_sec]
    good.sort(key=lambda ks: (ks[1]["cls"], -ks[1]["best_sec"], -ks[1]["max_px"]))
    return good


# ---------------------------------------------------------------- harita resmi
def draw_map(carla_map, candidates, width=2400, pad=60):
    """Yolları gri çizgi, adayları numaralı renkli daire olarak kuşbakışı çizer."""
    wps = carla_map.generate_waypoints(3.0)                  # yollar boyunca 3 m'de bir nokta
    xs = [w.transform.location.x for w in wps]
    ys = [w.transform.location.y for w in wps]
    x0, y0 = min(xs), min(ys)
    s = (width - 2 * pad) / (max(xs) - x0)                   # metre -> piksel
    height = int((max(ys) - y0) * s) + 2 * pad

    def px(x, y):
        # CARLA'da x doğu, y güney: resimde de y aşağı doğru artıyor, ters çevirmeye gerek yok
        return int((x - x0) * s) + pad, int((y - y0) * s) + pad

    img = np.full((height, width, 3), 30, np.uint8)         # koyu gri zemin
    for w in wps:                                            # her noktayı 3 m sonrakine bağla
        a = w.transform.location
        for n in w.next(3.0):
            b = n.transform.location
            cv2.line(img, px(a.x, a.y), px(b.x, b.y), (110, 110, 110), 2, cv2.LINE_AA)

    for no, (key, info) in enumerate(candidates, start=1):
        x, y, _ = parse_key(key)
        c = px(x, y)
        cv2.circle(img, c, 10, COLORS[info["cls"]], -1, cv2.LINE_AA)
        cv2.circle(img, c, 10, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, str(no), (c[0] + 12, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)

    for i, (cls, name) in enumerate(SINIF_ADLARI.items()):  # açıklama (lejant)
        y = 40 + i * 32
        cv2.circle(img, (40, y - 6), 10, COLORS[cls], -1, cv2.LINE_AA)
        cv2.putText(img, name, (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def draw_in_carla(world, candidates, minutes=10):
    """Her adayın üstüne numarasını yazar: CARLA penceresinde uçarak bakabilmek için."""
    for no, (key, info) in enumerate(candidates, start=1):
        x, y, z = parse_key(key)
        b, g, r = COLORS[info["cls"]]                        # COLORS BGR, carla.Color RGB ister
        world.debug.draw_string(carla.Location(x, y, z + 2.5), f"{no} {SINIF_ADLARI[info['cls']]}",
                                draw_shadow=True, color=carla.Color(r, g, b), life_time=60 * minutes)


# ---------------------------------------------------------------- ana akış
def main(argv=None):
    p = argparse.ArgumentParser(description="Demo için iyi levhaları bulur ve haritada gösterir")
    p.add_argument("--map", default="Town15")
    p.add_argument("--weather", default="ClearNoon")
    p.add_argument("--blur", type=float, default=0.0)
    p.add_argument("--min-px", type=float, default=60, help="dur, yol_ver, hiz_30 için en küçük boyut")
    p.add_argument("--min-px-small", type=float, default=40, help="yaya ve kasis için en küçük boyut")
    p.add_argument("--min-sec", type=float, default=1.5, help="art arda en az kaç saniye görünsün")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    args = p.parse_args(argv)

    candidates = pick_candidates(scan_signs(args.raw, args.map, args.weather, args.blur),
                                 args.min_px, args.min_px_small, args.min_sec)
    if not candidates:
        raise SystemExit("Eşikleri geçen levha yok; --min-px ya da --min-sec'i düşür.")

    print(f"{'no':>3}  {'sınıf':12s} {'en büyük':>8}  {'süre':>6}  görüldüğü rotalar (spawn)")
    for no, (key, s) in enumerate(candidates, start=1):
        print(f"{no:>3}  {SINIF_ADLARI[s['cls']]:12s} {s['max_px']:6.0f} px  {s['best_sec']:4.1f} sn  "
              f"{', '.join(map(str, sorted(s['spawns'])))}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table = [{"no": no, "key": key, "cls": s["cls"], "max_px": s["max_px"], "best_sec": s["best_sec"],
              "spawns": sorted(s["spawns"])} for no, (key, s) in enumerate(candidates, start=1)]
    (OUT_DIR / "sign_candidates.json").write_text(json.dumps(table, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(args.map):
        raise SystemExit(f"CARLA'da {args.map} yüklü değil (şu an: {world.get_map().name})")
    img = draw_map(world.get_map(), candidates)
    cv2.imencode(".png", img)[1].tofile(str(OUT_DIR / "sign_map.png"))   # Türkçe yolda da çalışır
    draw_in_carla(world, candidates)
    print(f"\n{len(candidates)} aday · harita: {OUT_DIR / 'sign_map.png'} · "
          f"CARLA'da numaralar 10 dk görünür")


if __name__ == "__main__":
    main()