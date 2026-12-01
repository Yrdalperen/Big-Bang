"""
Faz 0 - Keşif: CARLA haritalarındaki trafik levhalarını listeler.

Ne yapar?
  1) CARLA sunucusuna bağlanır.
  2) Seçilen haritayı (veya tüm haritaları) yükler.
  3) İki tür levha kaynağını sayar:
     a) "Aktör" levhalar  -> world.get_actors().filter("traffic.*")
        CARLA bunları tanır, türünü bilir (ör. traffic.stop, traffic.speed_limit.30).
        Etiketlemede (ground truth) asıl bunları kullanacağız.
     b) "Çevre nesnesi" levhalar -> world.get_environment_objects(TrafficSigns)
        Haritaya gömülü statik levha modelleri. Türü sadece mesh adından anlaşılır.
  4) Sonuçları ekrana ve experiments/results/sign_inventory.csv dosyasına yazar.

Kullanım (önce CarlaUE4.exe açık olmalı, proje klasöründen çalıştır):
  python main.py signs                 # şu an yüklü harita
  python main.py signs --map Town10HD  # tek harita
  python main.py signs --all           # tüm haritalar (birkaç dakika sürer)
  python main.py signs --map Town03 --show
      --show: levhaların yerini simülatör ekranında yazıyla gösterir.
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import carla

RESULTS_FILE = Path("experiments/results/sign_inventory.csv")


def short_name(map_path: str) -> str:
    """'/Game/Carla/Maps/Town03' -> 'Town03'"""
    return map_path.split("/")[-1]


def inspect_world(world, show: bool = False):
    """Yüklü dünyadaki levhaları sayar. (aktör sayacı, çevre nesnesi sayacı) döner."""
    # a) Aktör levhalar (trafik ışıkları dahil 'traffic.*' altında)
    actors = world.get_actors().filter("traffic.*")
    actor_counts = Counter(a.type_id for a in actors)

    # b) Haritaya gömülü statik levha modelleri
    label = getattr(carla.CityObjectLabel, "TrafficSigns", None) or getattr(
        carla.CityObjectLabel, "TrafficSign"
    )
    env_objs = world.get_environment_objects(label)
    # Mesh adlarındaki sayısal ekleri atıp gruplayalım: "SM_StopSign_12" -> "SM_StopSign"
    env_counts = Counter(o.name.rstrip("_0123456789") for o in env_objs)

    if show:
        for a in actors:
            if a.type_id == "traffic.traffic_light":
                continue
            world.debug.draw_string(
                a.get_location() + carla.Location(z=3.0),
                a.type_id.replace("traffic.", ""),
                color=carla.Color(255, 255, 0),
                life_time=120.0,
            )
        print("  Simülatörde sarı yazılar levhaların yerini gösteriyor (120 sn).")

    return actor_counts, env_counts


def print_report(map_name, actor_counts, env_counts):
    print(f"\n=== {map_name} ===")
    print("  Aktör levhalar (CARLA türünü biliyor):")
    if not actor_counts:
        print("    (yok)")
    for t, n in sorted(actor_counts.items()):
        print(f"    {t:35s} {n:4d}")
    print("  Çevre nesnesi levhalar (statik modeller):")
    if not env_counts:
        print("    (yok)")
    for t, n in sorted(env_counts.items()):
        print(f"    {t:35s} {n:4d}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="CARLA levha envanteri")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", help="Örn. Town03. Verilmezse yüklü harita kullanılır.")
    parser.add_argument("--all", action="store_true", help="Tüm haritaları tara.")
    parser.add_argument("--include-opt", action="store_true",
                        help="'_Opt' (katmanlı) kopyaları da tara.")
    parser.add_argument("--show", action="store_true",
                        help="Levha yerlerini simülatörde göster (tek harita için).")
    args = parser.parse_args(argv)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)  # harita yükleme uzun sürebilir

    if args.all:
        maps = sorted(client.get_available_maps())
        if not args.include_opt:
            maps = [m for m in maps if not m.endswith("_Opt")]
    elif args.map:
        maps = [args.map]
    else:
        maps = [None]  # mevcut harita

    rows = []
    skipped = []  # sorun çıkaran haritalar
    for m in maps:
        map_name = short_name(m) if m else "(yüklü harita)"
        try:
            if m is None:
                world = client.get_world()
                map_name = short_name(world.get_map().name)
            else:
                map_name = short_name(m)
                print(f"\nYükleniyor: {map_name} ...")
                world = client.load_world(m)
            world.tick() if world.get_settings().synchronous_mode else world.wait_for_tick()

            actor_counts, env_counts = inspect_world(world, show=args.show and len(maps) == 1)
        except RuntimeError as e:
            print(f"  ATLANDI: {map_name} ({e})")
            skipped.append(map_name)
            continue

        print_report(map_name, actor_counts, env_counts)
        for t, n in actor_counts.items():
            rows.append([map_name, "actor", t, n])
        for t, n in env_counts.items():
            rows.append([map_name, "environment", t, n])
    # Her taramanın kendi dosyası olsun, birbirinin üzerine yazmasın
    suffix = "all" if args.all else (maps[0] and short_name(maps[0])) or "current"
    out_file = RESULTS_FILE.with_name(f"sign_inventory_{suffix}.csv")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["map", "source", "type", "count"])
        w.writerows(rows)
    print(f"\nSonuçlar kaydedildi: {out_file}")
    if skipped:
        print(f"Atlanan haritalar: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
