"""Canlı tespit: CARLA'da araç sürer, her kareyi hattan geçirip ekranda gösterir.

Kayıtlı verideki hatla (pipeline.py) AYNI parçaları kullanır: run_frame (tespit → kes →
özellik → sınıflandır) ve draw. Fark sadece karenin nereden geldiği (disk yerine kamera).
Canlıda etiket olmadığı için ölçüm yapılmaz; ekranda süreler ve FPS gösterilir.

Senkron mod: simülasyon her adımda bizim işimizin bitmesini bekler. Hat yavaşsa görüntü
ağır çekim gibi akar ama hiçbir kare kaçmaz. --record ile kaydedilen video simülasyon
zamanıyla (20 FPS) yazılır, yani hat ne kadar yavaş olursa olsun video normal hızda oynar.

Kamera veri toplamadakiyle aynı: 1280x720, FOV 90, aynı konum (model bu görüntülerle eğitildi).

Tuşlar (görüntü penceresi seçiliyken):  q = çıkış,  s = ekran görüntüsü kaydet

Kullanım (repo kökünden, CARLA açıkken):
  .\\run live --model rf_hog-hsv_neg --detector src.image_processing.detect:detect
  .\\run live --model rf_hog-hsv_neg --detector src.image_processing.detect:detect --spawn 169 --record demo.mp4
"""
import argparse
import queue
import random
import time
import ctypes
import sys
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from src.evaluation.eval_detection import load_detector
from src.feature_extraction.preprocess import write_image
from src.integration.pipeline import GATE_TAU, draw, load_model, run_frame

IMG_W, IMG_H, FOV = 1280, 720, 90          # collect_data ile aynı
OUT_DIR = Path("experiments/results/live")


def overlay(img, lines):
    """Sol üst köşeye okunur (gölgeli) bilgi satırları yazar."""
    for i, text in enumerate(lines):
        y = 28 + i * 26
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)




def main(argv=None):
    p = argparse.ArgumentParser(description="Canlı tespit (CARLA)")
    p.add_argument("--model", required=True, help="experiments/models/<ad> (uzantısız)")
    p.add_argument("--detector", required=True, help="modul:fonksiyon (ör. src.image_processing.detect:detect)")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--map", default="Town15")
    p.add_argument("--no-reload", action="store_true",
                   help="harita zaten açıksa yeniden yükleme (~1 dk kazandırır)")
    p.add_argument("--weather", default="ClearNoon")
    p.add_argument("--blur", type=float, default=0.0)
    p.add_argument("--spawn", type=int, default=None, help="başlangıç noktası (boşsa rastgele)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--min-conf", type=float, default=0.0)
    p.add_argument("--scale", type=float, default=0.75, help="pencere boyutu çarpanı (ekrana sığsın diye)")
    p.add_argument("--record", default=None, help="videoyu kaydet (ör. demo.mp4, experiments/results/live/ altına)")
    p.add_argument("--traffic", type=int, default=0, help="NPC araç sayısı (0 = trafik yok)")
    p.add_argument("--gate", default=None, help="kaskad kapısı modeli (ör. rf_gate_hsv); boşsa kapı yok")
    p.add_argument("--gate-tau", type=float, default=GATE_TAU)
    p.add_argument("--no-pipeline", action="store_true",
                   help="CARLA ile hattı sırayla çalıştır (eski davranış, karşılaştırma için)")
    p.add_argument("--no-spectator", action="store_true",
                   help="CARLA penceresindeki izleyiciyi araca taşıma (-RenderOffScreen ile kullanılır)")
    args = p.parse_args(argv)

    if args.detector == "oracle":
        raise SystemExit("Canlıda etiket yok: --detector bir modul:fonksiyon olmalı.")
    if not isinstance(getattr(carla.WeatherParameters, args.weather, None), carla.WeatherParameters):
        raise SystemExit(f"Bilinmeyen hava ön ayarı: {args.weather}")

    # Model ve tespiti CARLA'ya bağlanmadan önce yükle: hata varsa hemen görünsün
    model, meta = load_model(args.model)
    detect = load_detector(args.detector)
    gate = None
    if args.gate:
        g_model, g_meta = load_model(args.gate)
        gate = (g_model, g_meta["features"])
        print(f"Kapı: {args.gate} (τ={args.gate_tau})")
    print(f"Model: {args.model} ({meta['algo']}, {meta['features']}) · tespit: {args.detector}")

    random.seed(args.seed)
    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    def timed_tick():
        """Bir sonraki kareyi üretir ve görüntü elimize geçene kadarki süreyi ölçer (ms).
        world.tick() sadece simülasyon adımını bitirince döner; kameranın çizimi sonra gelir.
        Bu yüzden görüntü kuyruğa düşene kadar bekliyoruz: 'kare hazır' süresi bu."""
        t0 = time.perf_counter()
        world.tick()
        img = images.get(timeout=5.0)
        return 1000 * (time.perf_counter() - t0), img

    tick_ms = total_tick = 0.0            # bu ikisi fonksiyonun DIŞINDA: döngü bunları kullanıyor
    world = client.get_world()
    if not (args.no_reload and world.get_map().name.endswith(args.map)):
        print(f"{args.map} yükleniyor...")
        world = client.load_world(args.map)
    world.set_weather(getattr(carla.WeatherParameters, args.weather))

    original_settings = world.get_settings()
    tm = client.get_trafficmanager(8000)
    actors, writer = [], None
    ticker, pending = ThreadPoolExecutor(max_workers=1), None   # tick'i arka planda çalıştıran tek işçi
    if sys.platform == "win32":
        # Windows zamanlayıcısı varsayılan 15,6 ms'de bir tıklar; waitKey(1) bu yüzden ~8 ms bekler.
        # Program çalışırken 1 ms'ye indir (oyunlar ve video oynatıcılar da bunu yapar).
        ctypes.windll.winmm.timeBeginPeriod(1)
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)

        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.find("vehicle.tesla.model3")
        vehicle_bp.set_attribute("role_name", "hero")
        spawn_points = world.get_map().get_spawn_points()
        if args.spawn is not None:
            candidates = [spawn_points[args.spawn]]
        else:
            candidates = spawn_points[:]
            random.shuffle(candidates)
        vehicle = None
        for sp in candidates:
            vehicle = world.try_spawn_actor(vehicle_bp, sp)
            if vehicle is not None:
                break
        if vehicle is None:
            raise RuntimeError("Araç için boş başlangıç noktası bulunamadı")
        actors.append(vehicle)
        vehicle.set_autopilot(True, tm.get_port())
                # Trafik: kırmızı araçlar levhalarla aynı renk maskesine düşebilir; canlıda bunu görmek istiyoruz
        if args.traffic:
            tm.set_hybrid_physics_mode(True)     # sadece bizim aracın yakınında tam fizik
            tm.set_hybrid_physics_radius(70.0)   # metre; kameranın levha gördüğü mesafeden fazla
            npc_bps = [bp for bp in bp_lib.filter("vehicle.*")
                       if int(bp.get_attribute("number_of_wheels")) == 4]
            free = [sp for sp in spawn_points if sp.location.distance(vehicle.get_location()) > 10]
            random.shuffle(free)
            n_npc = 0
            for sp in free[:args.traffic]:
                npc = world.try_spawn_actor(random.choice(npc_bps), sp)
                if npc is not None:
                    actors.append(npc)          # finally bloğu bunları da temizler
                    npc.set_autopilot(True, tm.get_port())
                    n_npc += 1
            print(f"Trafik: {n_npc} NPC araç")

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IMG_W))
        cam_bp.set_attribute("image_size_y", str(IMG_H))
        cam_bp.set_attribute("fov", str(FOV))
        cam_bp.set_attribute("motion_blur_intensity", str(args.blur))
        camera = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.5, z=2.4)), attach_to=vehicle)
        actors.append(camera)
        images = queue.Queue()
        camera.listen(images.put)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        if args.record:
            path = OUT_DIR / args.record
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (IMG_W, IMG_H))
            print(f"Video kaydı: {path}")

        spectator = world.get_spectator()
        print("Başladı. Pencere seçiliyken: q = çıkış, s = ekran görüntüsü")
        print(f"Mod: {'sıralı' if args.no_pipeline else 'boru hattı'}")
        n, total_ms, t_wall = 0, 0.0, time.perf_counter()
        max_pitch, steep = 0.0, 0   # en büyük eğim ve 4°'yi aşan kare sayısı
        fps_real, t_prev = 0.0, time.perf_counter()
        wait_ms = disp_ms = 0.0   
        total_wait = total_disp = 0.0

        world.tick()                          # ilk kare: boru hattını doldur
        image = images.get(timeout=5.0)
        while True:
            # Gerçek akış hızı (CARLA dahil), titremesin diye yumuşatılmış ortalama
            now = time.perf_counter()
            if n > 0:
                fps_real = 0.9 * fps_real + 0.1 / max(now - t_prev, 1e-6) if n > 1 else 1 / max(now - t_prev, 1e-6)
            t_prev = now

            # 1) Bu karenin (N) bilgilerini CARLA ilerlemeden ÖNCE oku: tick arka planda
            #    çalışırken CARLA'ya ikinci bir yerden soru sormuyoruz
            if not args.no_spectator:
                spectator.set_transform(camera.get_transform())
            v = vehicle.get_velocity()
            kmh = 3.6 * (v.x**2 + v.y**2 + v.z**2) ** 0.5
            pitch = vehicle.get_transform().rotation.pitch   # derece; + yokuş yukarı
            max_pitch = max(max_pitch, abs(pitch))
            steep += abs(pitch) > 4
            bgr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(IMG_H, IMG_W, 4)[:, :, :3].copy()

            # 2) Boru hattı: CARLA bir sonraki kareyi (N+1) arka planda üretirken biz N'i işleriz
            if not args.no_pipeline:
                pending = ticker.submit(timed_tick)
            preds, n_cand, t = run_frame(bgr, [], detect, model, meta["features"],
                                         args.min_side, args.min_conf,
                                         gate=gate, gate_tau=args.gate_tau)
            ms = sum(t.values())
            n += 1
            total_ms += ms
            t_disp = time.perf_counter()      # buradan waitKey'e kadar: hat dışı ekran işleri
            vis = draw(bgr, preds, [])
            overlay(vis, [
                f"hat: {ms:5.1f} ms   ort: {total_ms / n:5.1f} ms   akis: {fps_real:4.1f} FPS",
                f"detect {t['detect']:.0f} | features {t['features']:.0f} | predict {t['predict']:.0f}"
                f" | ekran {disp_ms:.0f} | carla bekleme {wait_ms:.0f} | carla uretim {tick_ms:.0f} ms",
                f"aday: {n_cand}   levha: {len(preds)}   hiz: {kmh:4.0f} km/s   egim: {pitch:+5.1f} deg"
            ])
            if writer is not None:
                writer.write(vis)

            show = cv2.resize(vis, None, fx=args.scale, fy=args.scale) if args.scale != 1 else vis
            cv2.imshow("BIG BANG - canli tespit", show)
            key = cv2.waitKey(1) & 0xFF
            disp_ms = 1000 * (time.perf_counter() - t_disp)
            total_disp += disp_ms
            if key == ord("q"):
                break                         # yarım kalan tick'i finally bekler
            if key == ord("s"):
                shot = OUT_DIR / f"shot_{datetime.now():%Y%m%d_%H%M%S}.jpg"
                write_image(shot, vis)
                print(f"Kaydedildi: {shot}")

            if args.no_pipeline:
                world.tick()                  # sıralı: şimdi üret, bekle
                image = images.get(timeout=5.0)
            else:
                t_wait = time.perf_counter()
                tick_ms, image = pending.result()   # kare hazır süresi + görüntünün kendisi
                wait_ms = 1000 * (time.perf_counter() - t_wait)
                total_tick += tick_ms
                total_wait += wait_ms
                pending = None

        wall = time.perf_counter() - t_wall
        print(f"\n{n} kare · hat ortalaması {total_ms / max(n, 1):.1f} ms · "
              f"gerçek akış {n / max(wall, 1e-6):.1f} FPS (CARLA dahil)")
        print(f"Eğim: en fazla {max_pitch:.1f}°, 4°'yi aşan kare: {steep} (%{100 * steep / max(n, 1):.1f})")
        print(f"Ortalama: ekran işleri {total_disp / max(n, 1):.1f} ms · "
              f"CARLA bekleme {total_wait / max(n, 1):.1f} ms · "
              f"CARLA üretim {total_tick / max(n, 1):.1f} ms")
    finally:
        if pending is not None:               # arka planda yarım kalan tick varsa bitmesini bekle
            try:
                pending.result(timeout=10)
            except Exception:
                pass
        ticker.shutdown(wait=False)
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        for actor in reversed(actors):
            if isinstance(actor, carla.Sensor):
                actor.stop()
            actor.destroy()
        if sys.platform == "win32":
            ctypes.windll.winmm.timeEndPeriod(1)   # zamanlayıcıyı eski haline bırak
        print("Temizlendi: CARLA eski ayarlarına döndü.")



if __name__ == "__main__":
    main()