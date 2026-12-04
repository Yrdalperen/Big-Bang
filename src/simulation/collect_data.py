"""
Faz 1: Veri toplama (görüntü + otomatik etiket)

Ne yapar?
  1) Haritayı temiz yükler, hava durumunu ayarlar, simülasyonu senkron moda alır.
  2) Bir aracı "hero" olarak oluşturur ve otomatik pilota bağlar.
  3) Araca aynı konumda RGB + derinlik kamerası takar.
  4) Her N adımda bir: görüntüyü kaydeder, görünen levhaları bulur, etiket dosyasını yazar.
  5) Bitince (ya da hata/Ctrl+C olursa) CARLA'yı eski hâline döndürür.

Çıktı: data/raw/<harita>_<hava>_b<blur>_<tarih_saat>/
         meta.json              oturum bilgileri (ayarlar, filtreler, kod sürümü)
         rgb/<kare_no>.png      kamera görüntüleri
         labels/<kare_no>.json  her karedeki görünür levhalar
         boxes/<kare_no>.png    (--draw ile) kontrol amaçlı kutulu görüntüler

Kullanım:
  .\run collect --frames 20 --spawn 169 --draw          # hızlı deneme
  .\run collect --frames 120 --spawn 169                # blursuz, açık hava
  .\run collect --frames 120 --spawn 169 --blur 0.45    # aynı rota, blurlu
  .\run collect --spawn 169 --weather HardRainNoon      # yağmurlu
"""
import argparse
import json
import queue
import random
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np

from src.simulation.projection import bbox_min_depth, bbox_to_2d, build_K
from src.simulation.signs import CLASSES, FRONT_SIGN, get_signs
from src.simulation.visibility import COLORS, OCCLUDED, OK, check, decode_depth, facing, occlusion_ratio

IMG_W, IMG_H, FOV = 1280, 720, 90
JPEG_QUALITY = 95   # görüntüler kalite 95 JPEG olarak saklanır (PNG'nin ~1/5'i boyutunda)

# Etiket formatı ya da filtre mantığı değiştiğinde 1 artır, nedenini yaz.
# 1: ilk sürüm (obj alanı)
# 2: sabit levha kimliği 'key' eklendi (BP levha adları yüklemeler arası değişiyor)
LABEL_VERSION = 2

def evaluate_signs(signs, image, depth, K, args):
    """
    Bu karede kameranın önündeki her levhayı değerlendirir.
    Döner: [{sign, box, status, cos, occ, dist}, ...]  (görünmeyenler de dahil, durumlarıyla)
    """
    # Görüntü çekildiği andaki kamera konumu (camera.get_transform() bir adım kayabilir)
    w2c = np.array(image.transform.get_inverse_matrix())
    cam_loc = image.transform.location
    depth_m = decode_depth(depth, IMG_H, IMG_W)   # karede bir kez çözülür

    results = []
    for s in signs:
        dist = s["bbox"].location.distance(cam_loc)
        if dist > args.max_dist:
            continue
        box = bbox_to_2d(s["bbox"], w2c, K, IMG_W, IMG_H)
        if box is None:
            continue
        cos_a = facing(s["bbox"], cam_loc, FRONT_SIGN[s["cls"]])
        status = check(box, cos_a, args.min_px, args.min_cos)
        occ = None
        if status == OK:
            occ = occlusion_ratio(depth_m, box, bbox_min_depth(s["bbox"], w2c))
            if occ > args.max_occ:
                status = OCCLUDED
        results.append({"sign": s, "box": box, "status": status,
                        "cos": cos_a, "occ": occ, "dist": dist})
    return results


def make_label(image, step, speed, results):
    """Etiket dosyasının içeriği: sadece görünür (OK) levhalar."""
    return {
        "frame": image.frame,
        "step": step,                 # oturum içindeki adım no (blurlu/blursuz eşleştirme için)
        "speed": round(speed, 2),     # m/s
        "signs": [
            {
                "id": r["sign"]["id"],
                "key": r["sign"]["key"],      # sabit levha kimliği (konum): test ayrımında bu kullanılır
                "obj": r["sign"]["name"],     # CARLA nesne adı: sadece hata ayıklama için (BP_ levhalarda sabit değil)
                "cls": r["sign"]["cls"],
                "name": CLASSES[r["sign"]["cls"]],
                "box": [round(v, 1) for v in r["box"]],   # [x1, y1, x2, y2] piksel
                "distance": round(r["dist"], 2),
                "cos": round(r["cos"], 3),
                "occlusion": round(r["occ"], 3),
            }
            for r in results if r["status"] == OK
        ],
    }


def draw_results(image, results):
    """Kontrol için: bütün değerlendirilen levhaları durum rengiyle çizer."""
    bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3].copy()
    for r in results:
        x1, y1, x2, y2 = map(int, r["box"])
        name = CLASSES[r["sign"]["cls"]]
        label = name if r["status"] == OK else f"{name}:{r['status']}"
        if r["occ"] is not None:
            label += f" {r['occ']:.2f}"
        color = COLORS[r["status"]]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(bgr, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return bgr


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
    parser.add_argument("--weather", default="ClearNoon",
                        help="CARLA hava ön ayarı: ClearNoon, CloudyNoon, WetNoon, HardRainNoon, ClearSunset, ClearNight ...")
    parser.add_argument("--blur", type=float, default=0.0,
                        help="Hareket bulanıklığı şiddeti: 0 = kapalı, 0.45 = CARLA varsayılanı")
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

    # Hava adını en başta kontrol et: harita yüklemeden (~1 dk) önce hata versin
    if not isinstance(getattr(carla.WeatherParameters, args.weather, None), carla.WeatherParameters):
        raise SystemExit(f"Bilinmeyen hava ön ayarı: {args.weather}")

    random.seed(args.seed)
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)

    # Her zaman temiz yükle: önceki çizimler (map_viewer) ve
    # yarıda kalmış araçlar görüntüye girmesin. ~1 dk sürebilir.
    print(f"{args.map} temiz olarak yükleniyor...")
    world = client.load_world(args.map)
    world.set_weather(getattr(carla.WeatherParameters, args.weather))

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

        # --- Araç: "hero" etiketiyle ---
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

        # --- Kameralar: RGB ve derinlik AYNI yerde olmalı (piksel piksel örtüşsünler) ---
        cam_tf = carla.Transform(carla.Location(x=1.5, z=2.4))

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IMG_W))
        cam_bp.set_attribute("image_size_y", str(IMG_H))
        cam_bp.set_attribute("fov", str(FOV))
        cam_bp.set_attribute("motion_blur_intensity", str(args.blur))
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

        # --- Çıktı klasörleri: her çalıştırma ayrı bir oturum ---
        stamp = datetime.now()
        session = f"{args.map}_{args.weather}_b{args.blur:g}_{stamp:%Y%m%d_%H%M%S}"
        session_dir = Path("data/raw") / session
        rgb_dir = session_dir / "rgb"
        label_dir = session_dir / "labels"
        box_dir = session_dir / "boxes"
        rgb_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(exist_ok=True)
        if args.draw:
            box_dir.mkdir(exist_ok=True)
        print(f"Oturum klasörü: {session_dir}")

        signs = get_signs(world)
        counts = {name: sum(1 for s in signs if CLASSES[s["cls"]] == name) for name in CLASSES.values()}
        print(f"Haritada {len(signs)} hedef levha: {counts}")
        K = build_K(IMG_W, IMG_H, FOV)

        # --- Oturum bilgileri: bu veri hangi ayarlarla üretildi? ---
                # --- Oturum bilgileri: bu veri hangi ayarlarla üretildi? ---
        meta = {
            "map": args.map, "spawn": args.spawn, "seed": args.seed,
            "weather": args.weather, "motion_blur": args.blur, "traffic": 0,
            "img_w": IMG_W, "img_h": IMG_H, "fov": FOV,
            "image_format": "jpg", "jpeg_quality": JPEG_QUALITY,
            "every": args.every, "frames": args.frames,
            "filters": {"max_dist": args.max_dist, "min_px": args.min_px,
                        "min_cos": args.min_cos, "max_occ": args.max_occ},
            "classes": CLASSES,
            "label_version": LABEL_VERSION,
            "date": stamp.isoformat(timespec="seconds"),
        }
        (session_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        spectator = world.get_spectator()
        saved, step, n_labels = 0, 0, 0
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

            name = f"{image.frame:06d}"
            bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3]
            cv2.imwrite(str(rgb_dir / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

            results = evaluate_signs(signs, image, depth, K, args)
            label = make_label(image, step, speed, results)
            (label_dir / f"{name}.json").write_text(json.dumps(label, ensure_ascii=False, indent=1), encoding="utf-8")
            n_labels += len(label["signs"])

            if args.draw:
                cv2.imwrite(str(box_dir / f"{name}.png"), draw_results(image, results))

            saved += 1
            print(f"\r{saved}/{args.frames} görüntü, {n_labels} levha etiketi", end="")

        print(f"\nBitti: {saved} görüntü, {n_labels} levha etiketi -> {session_dir}")

    finally:
        # Program NASIL biterse bitsin burası çalışır.
        # Senkron modda bırakırsak CARLA donar, o yüzden önce ayarları geri al.
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        for actor in reversed(actors):          # önce kameralar, sonra araç
            if isinstance(actor, carla.Sensor):
                actor.stop()
            actor.destroy()
        print("Temizlendi: CARLA eski ayarlarına döndü.")


if __name__ == "__main__":
    main()