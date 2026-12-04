"""
Faz 1 - Adım 1: Veri toplama (şimdilik sadece görüntü)

Ne yapar?
  1) Haritayı yükler (varsayılan Town15), simülasyonu senkron moda alır.
  2) Bir aracı "hero" olarak oluşturur ve otomatik pilota bağlar.
  3) Araca ön kamera takar; her N adımda bir görüntüyü kaydeder.
  4) Bitince (ya da hata/Ctrl+C olursa) CARLA'yı eski hâline döndürür.

Çıktı: data/raw/<harita>_<tarih_saat>/rgb/<kare_no>.png

Kullanım:
  .\run collect                        # Town15, 100 görüntü
  .\run collect --frames 20            # hızlı deneme
  .\run collect --map Town07 --every 5 # Town07, 5 adımda bir kayıt
"""
import argparse
import queue
import random
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np
from src.simulation.projection import bbox_min_depth, bbox_to_2d, build_K
from src.simulation.signs import CLASSES,FRONT_SIGN ,get_signs
from src.simulation.visibility import  COLORS, OCCLUDED, OK, check, decode_depth, facing, occlusion_ratio


IMG_W, IMG_H, FOV = 1280, 720, 90

def main(argv=None):
    parser = argparse.ArgumentParser(description="CARLA veri toplama (Faz 1)")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town15")
    parser.add_argument("--frames", type=int, default=100,
                        help="Kaydedilecek görüntü sayısı")
    parser.add_argument("--every", type=int, default=10,
                        help="Kaç simülasyon adımında bir kayıt yapılsın (10 adım = 0.5 sn)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Rastgelelik tohumu: aynı tohum = aynı başlangıç noktası")
    parser.add_argument("--spawn", type=int, default=None,
                        help="Başlangıç noktası numarası (numaralar için: .\\run map --map Town15)")
    parser.add_argument("--draw", action="store_true",
                        help="Levha kutularını çizip boxes/ klasörüne kaydet (kontrol için)")
    parser.add_argument("--max-dist", type=float, default=60.0,
                        help="Bu mesafeden (m) uzaktaki levhaları atla")
    parser.add_argument("--min-px", type=int, default=15,
                        help="Kutunun dar kenarı bundan küçükse etiketleme (piksel)")
    parser.add_argument("--min-cos", type=float, default=0.3,
                        help="Levha bu açıdan daha yandan görünüyorsa etiketleme (0.3 ≈ 72°)")
    parser.add_argument("--max-occ", type=float, default=0.4,
                        help="Kutunun bu orandan fazlası engelliyse etiketleme")
    args = parser.parse_args(argv)
    random.seed(args.seed)
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)

    # Her zaman temiz yükle: önceki çizimler (map_viewer) ve
    # yarıda kalmış araçlar görüntüye girmesin. ~1 dk sürebilir.
    print(f"{args.map} temiz olarak yükleniyor...")
    world = client.load_world(args.map)

    original_settings = world.get_settings()   # çıkışta geri yüklemek için
    tm = client.get_trafficmanager(8000)
    actors = []                                # oluşturduğumuz her şey (sonda silinecek)

    try:
        # --- Senkron mod: dünya sadece world.tick() deyince 0.05 sn ilerler ---
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)

        # --- Araç: "hero" etiketiyle, boş bir başlangıç noktasında ---
        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.find("vehicle.tesla.model3")
        vehicle_bp.set_attribute("role_name", "hero")

        spawn_points = world.get_map().get_spawn_points()
        if args.spawn is not None:
            # Kullanıcının seçtiği nokta
            vehicle = world.try_spawn_actor(vehicle_bp, spawn_points[args.spawn])
            if vehicle is None:
                raise RuntimeError(f"{args.spawn} numaralı başlangıç noktası dolu")
        else:
            # Rastgele boş bir nokta
            random.shuffle(spawn_points)
            vehicle = None
            for sp in spawn_points:
                vehicle = world.try_spawn_actor(vehicle_bp, sp)   # dolu noktada None döner
                if vehicle is not None:
                    break
            if vehicle is None:
                raise RuntimeError("Araç için boş başlangıç noktası bulunamadı")
        actors.append(vehicle)
        vehicle.set_autopilot(True, tm.get_port())

        # --- Ön kamera ---
        # --- Kameralar: RGB ve derinlik AYNI yerde olmalı (piksel piksel örtüşsünler) ---
        cam_tf = carla.Transform(carla.Location(x=1.5, z=2.4))

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IMG_W))
        cam_bp.set_attribute("image_size_y", str(IMG_H))
        cam_bp.set_attribute("fov", str(FOV))
        camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)
        actors.append(camera)
        images = queue.Queue()
        camera.listen(images.put)

        depth_bp = bp_lib.find("sensor.camera.depth")
        depth_bp.set_attribute("image_size_x", str(IMG_W))
        depth_bp.set_attribute("image_size_y", str(IMG_H))
        depth_bp.set_attribute("fov", str(FOV))
        depth_cam = world.spawn_actor(depth_bp, cam_tf, attach_to=vehicle)
        actors.append(depth_cam)
        depths = queue.Queue()
        depth_cam.listen(depths.put)
        # --- Çıktı klasörü: her çalıştırma ayrı bir oturum ---
        session = f"{args.map}_{datetime.now():%Y%m%d_%H%M%S}"
        out_dir = Path("data/raw") / session / "rgb"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Kayıt klasörü: {out_dir}")
        signs = get_signs(world)
        counts = {name: sum(1 for s in signs if CLASSES[s["cls"]] == name) for name in CLASSES.values()}
        print(f"Haritada {len(signs)} hedef levha: {counts}")
        K = build_K(IMG_W, IMG_H, FOV)
        if args.draw:
            box_dir = out_dir.parent / "boxes"
            box_dir.mkdir(exist_ok=True)

        spectator = world.get_spectator()
        saved, step = 0, 0
        while saved < args.frames:
            world.tick()                        # dünyayı 0.05 sn ilerlet
            image = images.get(timeout=5.0)     # bu adımın kamera karesi
            depth = depths.get(timeout=5.0)     # aynı adımın derinlik karesi
            if depth.frame != image.frame:
                raise RuntimeError(f"Kare uyuşmazlığı: rgb {image.frame}, derinlik {depth.frame}")
            step += 1

            # CARLA penceresinde kameranın gördüğünü izleyebilmek için
            spectator.set_transform(camera.get_transform())

            if step % args.every != 0:
                continue
            # Araç duruyorsa (ışık, başlangıç) aynı görüntüyü tekrar kaydetme
            v = vehicle.get_velocity()
            speed = (v.x**2 + v.y**2 + v.z**2) ** 0.5   # m/s
            if speed < 1.0:
                continue
            image.save_to_disk(str(out_dir / f"{image.frame:06d}.png"))
            if args.draw:
                # Görüntü çekildiği andaki kamera konumu (camera.get_transform() bir adım kayabilir)
                w2c = np.array(image.transform.get_inverse_matrix())
                cam_loc = image.transform.location
                bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3].copy()
                depth_m = decode_depth(depth, IMG_H, IMG_W)
                for s in signs:
                    if s["bbox"].location.distance(cam_loc) > args.max_dist:
                        continue
                    box = bbox_to_2d(s["bbox"], w2c, K, IMG_W, IMG_H)
                    if box is None:
                        continue
                    cos_a = facing(s["bbox"], cam_loc, FRONT_SIGN[s["cls"]])
                    status = check(box, cos_a, args.min_px, args.min_cos)
                    occ = None
                    if status == OK:
                        sign_z = bbox_min_depth(s["bbox"], w2c)
                        occ = occlusion_ratio(depth_m, box, sign_z)
                        if occ > args.max_occ:
                            status = OCCLUDED
                    x1, y1, x2, y2 = map(int, box)
                    color = COLORS[status]
                    name = CLASSES[s["cls"]]
                    label = name if status == OK else f"{name}:{status}"
                    if occ is not None:
                        label += f" {occ:.2f}"
                    cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(bgr, label, (x1, max(12, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                cv2.imwrite(str(box_dir / f"{image.frame:06d}.png"), bgr)
            saved += 1
            print(f"\r{saved}/{args.frames} görüntü kaydedildi", end="")

        print(f"\nBitti: {saved} görüntü -> {out_dir}")

    finally:
        # Program NASIL biterse bitsin burası çalışır.
        # Senkron modda bırakırsak CARLA donar, o yüzden önce ayarları geri al.
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        for actor in reversed(actors):          # önce kamera, sonra araç
            if isinstance(actor, carla.Sensor):
                actor.stop()
            actor.destroy()
        print("Temizlendi: CARLA eski ayarlarına döndü.")


if __name__ == "__main__":
    main()