"""
Harita görüntüleyici (keşif aracı)
- Haritayı yükler, kamerayı şehir merkezinin üstüne koyar.
- Yolları/şerit yönlerini yeşil, araç başlangıç noktalarını kırmızı çizer.

Çalıştırma:
  python main.py map                 # haritaları listeler, şu anki haritayı kullanır
  python main.py map --map Town10HD  # belirli bir haritayı yükler
"""
import argparse

import carla


def main(argv=None):
    parser = argparse.ArgumentParser(description="CARLA harita görüntüleyici")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", help="Örn. Town10HD. Verilmezse yüklü harita kullanılır.")
    args = parser.parse_args(argv)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)  # harita yükleme uzun sürebilir

    print("Kullanılabilir haritalar:")
    for name in sorted(client.get_available_maps()):
        print(" -", name.split("/")[-1])

    world = client.load_world(args.map) if args.map else client.get_world()
    carla_map = world.get_map()
    print(f"\nYüklenen harita: {carla_map.name}")

    # Merkeze en yakın spawn noktasını bul
    spawn_points = carla_map.get_spawn_points()
    center_x = sum(p.location.x for p in spawn_points) / len(spawn_points)
    center_y = sum(p.location.y for p in spawn_points) / len(spawn_points)
    center = min(spawn_points, key=lambda p: (p.location.x - center_x) ** 2
                                           + (p.location.y - center_y) ** 2)

    # Spectator kamerasını bu noktanın 35 m üstüne, aşağı bakacak şekilde koy
    # yaw sabit: her haritada ekranın yukarısı aynı yön (+X) olsun.
    # pitch -89.9: tam -90'da Unreal'da gimbal lock olup görüntü dönebiliyor.
    world.get_spectator().set_transform(carla.Transform(
        center.location + carla.Location(z=35),
        carla.Rotation(pitch=-89.9, yaw=0.0, roll=0.0)))

    debug = world.debug
    # Yeşil: yollar ve şerit yönleri
    for wp in carla_map.generate_waypoints(5.0):
        start = wp.transform.location
        end = start + wp.transform.get_forward_vector() * 2.0
        debug.draw_line(start, end, thickness=0.08,
                        color=carla.Color(0, 255, 0), life_time=0)
    # Kırmızı: araç başlangıç noktaları
    for sp in spawn_points:
        debug.draw_point(sp.location, size=0.15,
                         color=carla.Color(255, 0, 0), life_time=0)

    print("Yeşil çizgiler yolları, kırmızı noktalar araç başlangıç yerlerini gösteriyor.")
    input("Çıkmak için Enter'a bas...")


if __name__ == "__main__":
    main()
