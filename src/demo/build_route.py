"""Demo rotası planlayıcı (2. adım): seçilen levha zincirini sürülebilir bir rotaya çevirir.

1. adım (plan_route.py) numaralı aday levhaları verdi. Burada bir sıra seçiyoruz, örn. 84 11 26 4.
Her levha için CARLA'ya şunu soruyoruz: "Bu levhanın YÜZÜNE doğru giden şerit hangisi?"

  Levhanın yüzünün baktığı yön = yüzey normali (veri toplamadaki facing() ile aynı hesap).
  Levhaya karşıdan yaklaşan aracın gidiş yönü bu normalin TERSİ olmalı:
      şerit_yönü · normal ≈ -1   (iç çarpım; -1 = tam karşı, 0 = yandan, +1 = arkadan)
  Levhanın önündeki yol noktalarına bakıp bu koşulu sağlayan en yakın şeridi seçiyoruz.

Bulunan her şerit için iki nokta: levhadan APPROACH_M metre önce (düz yaklaşma) ve
AFTER_M metre sonra. Trafik yöneticisine set_path ile bu noktaları sırayla veriyoruz;
aradaki yolu kendisi bulur ama artık levhaların önünden doğru yönde geçmek ZORUNDA.

Çıktı:
  experiments/configs/demo_route.json   rota (record_demo.py --route ile kullanılır; repoya girer)
  experiments/results/demo/route_map.png kuşbakışı: seçilen levhalar ve yaklaşma okları
  CARLA penceresinde yeşil oklar + sıra numaraları (10 dk)

Kullanım (repo kökünden, CARLA açık ve Town15 yüklüyken; önce plan_route çalışmış olmalı):
  .venv\\Scripts\\python.exe -m src.demo.build_route --signs 84 11 26 102 4 52
"""
import argparse
import json
import math
from pathlib import Path

import carla
import cv2

from src.demo.plan_route import OUT_DIR, draw_map
from src.machine_learning.dataset_index import SINIF_ADLARI
from src.simulation.signs import FRONT_SIGN, get_signs

ROUTE_FILE = Path("experiments/configs/demo_route.json")
APPROACH_M = 40.0          # levhadan kaç metre önce düz yaklaşmaya başlansın
AFTER_M = 8.0              # levhayı geçtikten kaç metre sonraki nokta
MAX_DOT = -0.7             # şerit_yönü · normal bundan küçük olmalı (≈ en fazla 45° sapma)
SEARCH_M = range(2, 18, 2) # levhanın önünde kaç metreye kadar şerit aranacak


def unit2d(x, y):
    n = math.hypot(x, y)
    return (x / n, y / n) if n > 1e-6 else (0.0, 0.0)


def sign_normal(sign):
    """Levha yüzünün baktığı yön (yatay birim vektör). visibility.facing() ile aynı tanım."""
    v = sign["bbox"].rotation.get_right_vector()
    f = FRONT_SIGN[sign["cls"]]
    return unit2d(v.x * f, v.y * f)


def find_lane(carla_map, sign):
    """Levhanın yüzüne doğru giden en yakın şerit noktası (yoksa None) ve iç çarpımı."""
    loc = sign["bbox"].location
    nx, ny = sign_normal(sign)
    best, best_d, best_dot = None, float("inf"), None
    for d in SEARCH_M:                                   # levhanın önünde, normal boyunca ilerle
        p = carla.Location(loc.x + nx * d, loc.y + ny * d, loc.z)
        wp = carla_map.get_waypoint(p, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            continue
        for cand in (wp, wp.get_left_lane(), wp.get_right_lane()):   # komşu şeritler de aday
            if cand is None or cand.lane_type != carla.LaneType.Driving:
                continue
            f = cand.transform.get_forward_vector()
            fx, fy = unit2d(f.x, f.y)
            dot = fx * nx + fy * ny
            if dot > MAX_DOT:
                continue                                 # levhaya karşıdan gitmiyor
            c = cand.transform.location
            dist = math.hypot(c.x - loc.x, c.y - loc.y)
            if dist < best_d:
                best, best_d, best_dot = cand, dist, dot
    return best, best_dot

def parse_sign(text):
    """Levha numarası, önce ve sonra mesafesi (m). Boş bırakılan varsayılan değeri alır:
         '78'       -> (78, 40, 8)
         '78:40:30' -> (78, 40, 30)   levhadan 40 m önce başla, 30 m sonra bitir
         '78::30'   -> (78, 40, 30)   sadece sonu uzat
    Kesitin başını uzatmak = önce'yi artır; sonunu uzatmak = sonra'yı artır."""
    parts = text.split(":")
    before = float(parts[1]) if len(parts) > 1 and parts[1] else APPROACH_M
    after = float(parts[2]) if len(parts) > 2 and parts[2] else AFTER_M
    return int(parts[0]), before, after

def main(argv=None):
    p = argparse.ArgumentParser(description="Levha zincirinden demo rotası kurar")
    p.add_argument("--signs", nargs="+", required=True,
                   help="plan_route numaraları, kesit sırasıyla; 78:70 = 78 numara, 70 m önceden başla")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    args = p.parse_args(argv)

    table = {r["no"]: r for r in json.loads((OUT_DIR / "sign_candidates.json").read_text(encoding="utf-8"))}
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    carla_map = world.get_map()
    by_key = {s["key"]: s for s in get_signs(world)}    # key -> CARLA'daki levha (kutu, yön)

    route, chosen, ok = [], [], True
    print(f"{'no':>3}  {'sınıf':12s} {'şerit':>14}  {'karşıdan':>8}")
    for no, approach_m, after_m in map(parse_sign, args.signs):
        row = table[no]
        sign = by_key.get(row["key"])
        if sign is None:
            print(f"{no:>3}  {row['key']}  CARLA'da bulunamadı (harita doğru mu?)")
            ok = False
            continue
        wp, dot = find_lane(carla_map, sign)
        name = SINIF_ADLARI[row["cls"]]
        if wp is None:
            print(f"{no:>3}  {name:12s} {'YOK':>14}  -> bu levhaya karşıdan giden şerit yok, çıkar")
            ok = False
            continue
        before = wp.previous(approach_m)[0]              # yol boyunca geriye (virajı takip eder)
        after = wp.next(after_m)[0]
        route.append({"no": no, "key": row["key"], "cls": row["cls"],
                      "approach": [before.transform.location.x, before.transform.location.y,
                                   before.transform.location.z, before.transform.rotation.yaw],
                      "after": [after.transform.location.x, after.transform.location.y,
                                after.transform.location.z]})
        chosen.append((row["key"], {"cls": row["cls"]}))
        print(f"{no:>3}  {name:12s} {f'yol {wp.road_id} şerit {wp.lane_id}':>14}  {-dot:7.2f}")

    if not ok:
        raise SystemExit("\nBazı levhalar kullanılamıyor: listeden çıkarıp tekrar çalıştır.")

    # CARLA'da göster: her levha için yaklaşma oku, sıra numarası; levhalar arası ince çizgi
    dbg = world.debug
    for i, r in enumerate(route, start=1):
        a = carla.Location(*r["approach"][:3]) + carla.Location(z=1.0)
        b = carla.Location(*r["after"]) + carla.Location(z=1.0)
        dbg.draw_arrow(a, b, thickness=0.3, arrow_size=1.0, color=carla.Color(0, 255, 0), life_time=600)
        dbg.draw_string(a + carla.Location(z=2.0), f"{i}. {SINIF_ADLARI[r['cls']]} ({r['no']})",
                        draw_shadow=True, color=carla.Color(0, 255, 0), life_time=600)
        if i > 1:                                        # sırayı göstermek için (gerçek yol değil)
            prev = carla.Location(*route[i - 2]["after"]) + carla.Location(z=1.0)
            dbg.draw_line(prev, a, thickness=0.1, color=carla.Color(255, 255, 0), life_time=600)

    # Kuşbakışı resim: sadece seçilen levhalar, numaraları rotadaki sıra
    img = draw_map(carla_map, chosen)
    cv2.imencode(".png", img)[1].tofile(str(OUT_DIR / "route_map.png"))

    ROUTE_FILE.write_text(json.dumps({"map": carla_map.name.split("/")[-1], "signs": route},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nRota: {ROUTE_FILE} · resim: {OUT_DIR / 'route_map.png'} · CARLA'da yeşil oklar (10 dk)")
    print("Deneme: .\\run demo --route experiments/configs/demo_route.json --skip-orbit --detect-sec 60")


if __name__ == "__main__":
    main()