"""
Faz 1 - Adım 4b: Kapsama ölçümü ve çekim planı.

1) Ölç:     data/raw içindeki oturumların etiketlerinden, hangi levhanın (key)
            kaç kırpımla görüldüğünü sayar.
2) Planla:  Yeterince görülmemiş levhalar için, en az sayıda başlangıç noktasıyla
            en çok levhayı kapsayan bir çekim listesi önerir (açgözlü küme kapsama).

Döngü:  coverage -> öneriyi çek (collect) -> coverage -> ... eksik kalmayana kadar

Kullanım:
  .\run coverage                     # Town15, ClearNoon, blursuz oturumlar
  .\run coverage --min-crops 5       # levha en az 5 kırpımla görülmüş olsun
  .\run coverage --map Town07
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import carla

from src.simulation.find_routes import signs_ahead
from src.simulation.signs import CLASSES, get_signs


def load_crops(map_name, weather, blur):
    """
    Bu koşullarla toplanmış oturumların etiketlerini okur.
    Döner: (Counter: key -> kırpım sayısı, oturum adları listesi)
    """
    crops = Counter()
    sessions = []
    for meta_file in sorted(Path("data/raw").glob("*/meta.json")):
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if (meta.get("map") != map_name or meta.get("weather") != weather
                or meta.get("motion_blur") != blur
                or meta.get("label_version", 1) < 2):   # 'key' alanı sürüm 2 ile geldi
            continue
        sessions.append(meta_file.parent.name)
        for label_file in (meta_file.parent / "labels").glob("*.json"):
            for s in json.loads(label_file.read_text(encoding="utf-8"))["signs"]:
                crops[s["key"]] += 1
    return crops, sessions


def greedy_plan(spawns, targets, min_dist, max_dist):
    """
    Açgözlü küme kapsama: her turda, henüz kapsanmamış levhalardan
    en çoğunu gören başlangıç noktasını seç.
    Döner: ([(spawn_no, [key, ...]), ...], ulaşılamayan key kümesi)
    """
    sees = {}                                            # spawn no -> gördüğü levha key'leri
    for i, sp in enumerate(spawns):
        keys = {s["key"] for _, cos_a, s in signs_ahead(sp, targets, min_dist, max_dist)
                if cos_a > 0.3}                          # sadece ön yüzü dönük olanlar
        if keys:
            sees[i] = keys

    remaining = {s["key"] for s in targets}
    plan = []
    while remaining and sees:
        best = max(sees, key=lambda i: len(sees[i] & remaining))
        new = sees.pop(best) & remaining
        if not new:                                      # kimse yeni bir şey görmüyor
            break
        plan.append((best, sorted(new)))
        remaining -= new
    return plan, remaining


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kapsama ölçümü ve çekim planı")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town15")
    parser.add_argument("--weather", default="ClearNoon", help="Hangi koşuldaki oturumlar sayılsın")
    parser.add_argument("--blur", type=float, default=0.0, help="Hangi blur ayarındaki oturumlar sayılsın")
    parser.add_argument("--min-crops", type=int, default=3,
                        help="Bir levha en az bu kadar kırpımla görüldüyse kapsanmış sayılır")
    parser.add_argument("--min-dist", type=float, default=20.0)
    parser.add_argument("--max-dist", type=float, default=120.0)
    args = parser.parse_args(argv)

    crops, sessions = load_crops(args.map, args.weather, args.blur)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not world.get_map().name.endswith(args.map):
        print(f"{args.map} yükleniyor...")
        world = client.load_world(args.map)
    signs = get_signs(world)

    # --- 1) Kapsama tablosu ---
    print(f"\nKapsama: {args.map}, {args.weather}, blur {args.blur:g} | {len(sessions)} oturum")
    print(f"  {'sınıf':12s} {'kapsanan/toplam':>16s} {'kırpım':>8s}")
    for cls_id, name in CLASSES.items():
        keys = [s["key"] for s in signs if s["cls"] == cls_id]
        covered = sum(1 for k in keys if crops[k] >= args.min_crops)
        n_crops = sum(crops[k] for k in keys)
        print(f"  {name:12s} {covered:>8d}/{len(keys):<7d} {n_crops:>8d}")

    # --- 2) Eksikler için çekim listesi ---
    targets = [s for s in signs if crops[s["key"]] < args.min_crops]
    spawns = world.get_map().get_spawn_points()
    plan, unreachable = greedy_plan(spawns, targets, args.min_dist, args.max_dist)

    n_planned = len(targets) - len(unreachable)
    print(f"\nÇekim listesi: {len(plan)} başlangıç noktası, {n_planned} eksik levhayı kapsıyor")
    for i, keys in plan:
        by_cls = Counter(k.split("@")[0] for k in keys)
        desc = ", ".join(f"{n} {c}" for c, n in by_cls.most_common())
        print(f"  spawn {i:4d} -> {len(keys):2d} levha ({desc})")

    if unreachable:
        by_cls = Counter(k.split("@")[0] for k in unreachable)
        print(f"\nHiçbir başlangıç noktasının önünde olmayan {len(unreachable)} levha: {dict(by_cls)}")
        print("  (Bunlara ancak araç bir süre sürüp döndükten sonra ulaşılır.)")

    print(f"\nÇekim:  .\\run collect --map {args.map} --spawn <no> --frames 50"
          f"{'' if args.weather == 'ClearNoon' else ' --weather ' + args.weather}"
          f"{'' if args.blur == 0 else f' --blur {args.blur:g}'}")


if __name__ == "__main__":
    main()