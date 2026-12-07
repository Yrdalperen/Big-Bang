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
    parser.add_argument("--goto", type=int, default=None,help="Kamerayı bu numaralı başlangıç noktasının arkasına götürür")
    args = parser.parse_args(argv)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)  # harita yükleme uzun sürebilir

    print("Kullanılabilir haritalar:")
    for name in sorted(client.get_available_maps()):
        print(" -", name.split("/")[-1])

    world = client.get_world()
    if args.map and not world.get_map().name.endswith(args.map):
        print(f"{args.map} yükleniyor...")
        world = client.load_world(args.map)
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
    spectator = world.get_spectator()
    if args.goto is not None:
        if not 0 <= args.goto < len(spawn_points):
            print(f"Geçersiz numara: 0 ile {len(spawn_points) - 1} arasında olmalı")
            return
        sp = spawn_points[args.goto]
        fwd = sp.get_forward_vector()   # aracın bakacağı yön (birim vektör)
        # Noktanın 15 m arkasına, 10 m yukarısına geç; yol yönüne, hafif aşağı bak
        cam_loc = carla.Location(x=sp.location.x - fwd.x * 15,
                                 y=sp.location.y - fwd.y * 15,
                                 z=sp.location.z + 10)
        spectator.set_transform(carla.Transform(
            cam_loc, carla.Rotation(pitch=-30, yaw=sp.rotation.yaw)))
        print(f"Kamera {args.goto} numaralı noktanın arkasında, aracın gideceği yöne bakıyor.")
    else:
        spectator.set_transform(carla.Transform(
            center.location + carla.Location(z=35),
            carla.Rotation(pitch=-89.9, yaw=0.0, roll=0.0)))

    debug = world.debug
    # Yeşil: yollar ve şerit yönleri
    for wp in carla_map.generate_waypoints(5.0):
        start = wp.transform.location
        end = start + wp.transform.get_forward_vector() * 2.0
        debug.draw_line(start, end, thickness=0.08,
                        color=carla.Color(0, 255, 0), life_time=0)
     # Kırmızı: araç başlangıç noktaları + numaraları (collect --spawn için)
    for i, sp in enumerate(spawn_points):
        debug.draw_point(sp.location, size=0.15,
                         color=carla.Color(255, 0, 0), life_time=0)
        debug.draw_string(sp.location + carla.Location(z=2.0), str(i),
                          color=carla.Color(255, 255, 255), life_time=600.0)
    print(f"{len(spawn_points)} başlangıç noktası numaralandırıldı.")

    print("Yeşil çizgiler yolları, kırmızı noktalar araç başlangıç yerlerini gösteriyor.")
    input("Çıkmak için Enter'a bas...")


if __name__ == "__main__":
    main()
