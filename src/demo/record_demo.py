"""Sinematik demo videosu (Faz 6): kamera aracın etrafında döner, hava değişir, sonra tespit.

Sahneler (çekim listesi aşağıdaki SENARYO bölümünde, videoyu değiştirmek için genelde
sadece orayı değiştirmek yeter):
  1) Yörünge : araç duruyor, kamera etrafında dönüyor, her yarım turda hava değişiyor
  2) Uçuş    : kamera yörüngeden süzülüp veri topladığımız kamera konumuna iniyor
  3) Tespit  : KESİTLER. Her kesit bir levhanın 40 m önünde başlar, levhayı geçince biter;
               her kesit başka bir havada çekilir. Kesitler arasında araç bir sonraki levhanın
               önüne ışınlanır, videoda kısa bir karartmayla geçilir. Böylece boş yol hiç yok.
               Hat live.py ile aynı (run_frame); köşede ölçülen gerçek işlem süresi yazar.

Kameralar ve çözünürlük:
  - "Sinema kamerası" (1. ve 2. sahne): araca bağlı DEĞİL, yerini her karede biz koyarız. Video
    çözünürlüğünde (1920x1080) çeker.
  - 3. sahnede iki kamera AYNI yerde (araca bağlı, x=1.5 z=2.4, FOV 90):
      "tespit kamerası" 1280x720 -> hattın gördüğü görüntü (model bu çözünürlükle eğitildi,
                                    Kaan'ın eşikleri ve 20 px filtresi bu boyuta göre seçildi)
      "HD kamera"       1920x1080 -> videoya giren görüntü
    Konum ve FOV aynı, en/boy oranı aynı (16:9) olduğu için iki görüntü aynı sahnenin
    farklı çözünürlükteki hali; kutuları sadece 1920/1280 = 1,5 ile çarpıp HD'ye çizeriz.
  Uçuş tam bu konumda bittiği (ve FOV aynı olduğu) için sahneler arası geçiş görünmez.

Neden video akıcı?
  Senkron modda dünya biz world.tick() demeden ilerlemez (stop-motion çekimi gibi).
  Bir karenin işlenmesi 80 ms de sürse video FPS kadar akıcı çıkar; sadece çekim uzun sürer.
  Ekrandaki ms değeri ise o karenin GERÇEK işlem süresidir (dürüst ölçüm).

Çıktı: experiments/results/demo/<zaman>/
  frames/00000.jpg ...  yüksek kaliteli kareler (montaj ya da ffmpeg için)
  preview.mp4           hızlı bakmak için video
  scenes.txt            hangi sahne hangi karede başlıyor (montajda işe yarar)

Rota (levha listesi) build_route.py ile hazırlanır: experiments/configs/demo_route.json

Kullanım (repo kökünden, CARLA açıkken):
  .\\run demo --route experiments/configs/demo_route.json
  .\\run demo --route experiments/configs/demo_route.json --no-reload --skip-orbit   # sadece kesitler
Pencere seçiliyken q: çekimi durdurur (o ana kadarki kareler kaydedilmiş olur).
"""
import argparse
import json
import math
import queue
import random
from collections import namedtuple
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.evaluation.eval_detection import load_detector
from src.feature_extraction.preprocess import write_image
from src.integration.pipeline import GATE_TAU, draw, load_model, run_frame
from src.machine_learning.dataset_index import SINIF_ADLARI

# ================================================================ SENARYO
FPS = 30                       # video kare hızı = simülasyon adımı (1/30 sn)
WEATHERS = [                   # (CARLA ön ayarı, ekranda yazacak ad)  -> eğitim setimizdeki 5 koşul
    ("ClearNoon",    "Açık Hava"),
    ("CloudyNoon",   "Bulutlu"),
    ("WetNoon",      "Islak Zemin"),
    ("HardRainNoon", "Şiddetli Yağmur"),
    ("ClearSunset",  "Gün Batımı"),
]
SETTLE_SEC = 1.0               # araç doğduktan sonra yere otursun (kaydedilmez)
TURN_DEG = 180                 # her hava durumunda kameranın döndüğü açı (180 = yarım tur)
TURN_SEC = 3.0                 # o açıyı dönme süresi
BLEND_SEC = 1.5                # her parçanın başında önceki havadan yenisine geçiş süresi
ORBIT_RADIUS = 9.0             # metre, kameranın araca uzaklığı (uzak = çevre ve gökyüzü daha çok görünür)
ORBIT_HEIGHT = 3.0             # metre, kameranın yerden yüksekliği
LOOK_Z = 2.2                   # kamera bu yüksekliğe bakar; kameraya yakın = neredeyse düz bakış,
                               # araç kadrajın altında, üst yarıda gökyüzü (hava durumu belli olsun)
FLY_SEC = 3.0
CLIP_SPEED = 8.0               # m/s (~30 km/s): kesit başında araca verilen hız, duruştan başlamasın
CLIP_MAX_SEC = 20.0            # bir kesit en fazla bu kadar sürer (araç takılırsa diye emniyet)
CLIP_END_M = 4.0               # aracın "levhayı geçti" noktasına bu kadar yaklaşınca kesit biter
FADE_SEC = 0.4                 # kesit başında siyahtan açılma süresi
# Trafik (--traffic): haritanın tamamına değil, her kesitin çevresine konur, kesit bitince silinir.
TRAFFIC_CAR_M = (25, 50, 75, 100)    # kesit başından bu kadar ileride, KARŞI şeride birer araç (bize doğru gelir)
TRAFFIC_WALKER_M = (10, 25, 40, 55)  # bu mesafelerin yanındaki kaldırıma birer yaya
WALKER_SPEED = 1.4                   # m/s, normal yürüme

IMG_W, IMG_H, FOV = 1280, 720, 90          # tespit kamerası: collect_data / live ile aynı, DEĞİŞTİRME
VIDEO_W, VIDEO_H = 1920, 1080              # video çözünürlüğü (16:9 kalmalı; 2560x1440 da olur, çekim yavaşlar)
S = VIDEO_H / 720                          # yazı boyutları ve konumları buna göre ölçeklenir
DET_X, DET_Z = 1.5, 2.4                    # tespit kamerasının araca göre konumu (collect_data ile aynı)
OUT_DIR = Path("experiments/results/demo")

# Kamera pozu ARACA GÖRE (yerel): x ileri, y sağ, z yukarı (metre), pitch/yaw derece.
# carla.Transform yerine basit bir demet: üzerinde rahatça matematik yapabilelim diye.
Pose = namedtuple("Pose", "x y z pitch yaw")
DET_POSE = Pose(DET_X, 0.0, DET_Z, 0.0, 0.0)

# Yörünge tam aracın ARKASINDA (180°) bitmeli ki uçuş arkadan, tavanın üstünden geçerek
# tespit kamerasına insin. Toplam dönüş (TURN_DEG x hava sayısı) bilindiği için başlangıç
# açısını geriye doğru hesaplıyoruz: 5 x 180 = 900° → başlangıç 180 - 900 = -720 ≡ 0° (aracın önü).
TOTAL_TURN = TURN_DEG * len(WEATHERS)
START_ANGLE = (180 - TOTAL_TURN) % 360


class StopRecording(Exception):
    """Kullanıcı q'ya bastı."""


# ================================================================ matematik
def smoothstep(t):
    """0→1 arası yumuşak geçiş: yavaş başlar, yavaş biter ("ease in/out")."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def orbit_pose(angle_deg):
    """Aracın etrafındaki dairede, açısı angle_deg olan nokta ve oradan araca bakış.
    angle 180 = aracın tam arkası, 90 = sağı, 0 = önü."""
    a = math.radians(angle_deg)
    x, y = ORBIT_RADIUS * math.cos(a), ORBIT_RADIUS * math.sin(a)
    yaw = math.degrees(math.atan2(-y, -x))                               # kameradan merkeze
    pitch = -math.degrees(math.atan2(ORBIT_HEIGHT - LOOK_Z, ORBIT_RADIUS))  # eksi = aşağı
    return Pose(x, y, ORBIT_HEIGHT, pitch, yaw)


def angle_diff(a, b):
    """a'dan b'ye en kısa dönüş (derece, -180..180). 350→10 için +20 verir, -340 değil."""
    return (b - a + 180) % 360 - 180


def lerp_pose(a, b, t):
    """İki poz arasında t (0..1) oranında ara poz. Açılar en kısa yoldan döner."""
    return Pose(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t,
                a.pitch + angle_diff(a.pitch, b.pitch) * t,
                a.yaw + angle_diff(a.yaw, b.yaw) * t)


def to_world(vehicle_tf, pose):
    """Araca göre pozu dünya koordinatına çevirir (araç düz zeminde varsayımı:
    sadece yaw ile döndürüyoruz, 1. ve 2. sahnede araç durduğu için bu yeterli)."""
    v = vehicle_tf.location
    yaw = math.radians(vehicle_tf.rotation.yaw)
    wx = v.x + pose.x * math.cos(yaw) - pose.y * math.sin(yaw)    # 2B dönme matrisi
    wy = v.y + pose.x * math.sin(yaw) + pose.y * math.cos(yaw)
    return carla.Transform(carla.Location(x=wx, y=wy, z=v.z + pose.z),
                           carla.Rotation(pitch=pose.pitch, yaw=vehicle_tf.rotation.yaw + pose.yaw))


WEATHER_FIELDS = ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity",
                  "fog_density", "fog_distance", "wetness", "sun_altitude_angle", "sun_azimuth_angle")


def lerp_weather(a, b, t):
    """İki hava durumunun parametrelerini karıştırır: t=0 → a, t=1 → b."""
    t = smoothstep(t)
    w = carla.WeatherParameters()
    for f in WEATHER_FIELDS:
        setattr(w, f, getattr(a, f) + (getattr(b, f) - getattr(a, f)) * t)
    return w


def preset(name):
    return getattr(carla.WeatherParameters, name)


def fade(t, duration, fade_sec=0.5):
    """Yazı saydamlığı: başta belirir, sonda kaybolur (0..1)."""
    return max(0.0, min(1.0, t / fade_sec, (duration - t) / fade_sec))


# ================================================================ yazı
# cv2.putText Türkçe harf (ş, ğ, ı) çizemez, bu yüzden yazıları Pillow ile yazıyoruz.
def load_font(size, bold=False):
    names = ["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]
    for n in names + ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(n, size)    # Windows'ta C:\Windows\Fonts'tan bulur
        except OSError:
            pass
    return ImageFont.load_default(size)


FONT_BIG = load_font(int(54 * S), bold=True)
FONT_SMALL = load_font(int(24 * S))


def put_texts(img, items):
    """items: [(yazı, (x, y), font, saydamlık 0..1)]. Hepsini tek seferde, siyah kenarlı yazar.
    x negatifse sağdan hizalar (HUD'u sağ üst köşeye koymak için)."""
    items = [it for it in items if it[3] > 0]
    if not items:
        return img
    base = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for text, (x, y), font, alpha in items:
        if x < 0:
            x = base.size[0] + x - d.textlength(text, font=font)
        a = int(255 * alpha)
        d.text((x, y), text, font=font, fill=(255, 255, 255, a),
               stroke_width=3, stroke_fill=(0, 0, 0, a))
    out = Image.alpha_composite(base, layer).convert("RGB")
    return cv2.cvtColor(np.asarray(out), cv2.COLOR_RGB2BGR)


# ================================================================ kayıt
class Recorder:
    """Kareleri diske yazar, önizleme videosunu üretir, pencerede gösterir."""

    def __init__(self, out_dir, scale):
        self.out_dir = out_dir
        self.frames = out_dir / "frames"
        self.frames.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(out_dir / "preview.mp4"),
                                      cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VIDEO_W, VIDEO_H))
        self.scale, self.n, self.scenes = scale, 0, []

    def scene(self, name):
        self.scenes.append((self.n, name))
        print(f"[kare {self.n:5d}] sahne: {name}")

    def add(self, img):
        write_image(self.frames / f"{self.n:05d}.jpg", img)   # Türkçe yolda da çalışır
        self.writer.write(img)
        self.n += 1
        show = cv2.resize(img, None, fx=self.scale, fy=self.scale) if self.scale != 1 else img
        cv2.imshow("BIG BANG - demo cekimi", show)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise StopRecording

    def close(self):
        self.writer.release()
        cv2.destroyAllWindows()
        lines = [f"{n / FPS:7.2f} sn  kare {n:5d}  {name}" for n, name in self.scenes]
        (self.out_dir / "scenes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_bgr(image):
    """CARLA görüntüsü (BGRA bayt dizisi) → OpenCV görüntüsü (BGR). Boyutu görüntünün kendisinden alır."""
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)[:, :, :3].copy()


def scale_preds(preds, s):
    """Tespit kamerasındaki (1280x720) kutuları HD görüntüye taşır: koordinatlar s ile çarpılır."""
    return [{**p, "box": [c * s for c in p["box"]]} for p in preds]


def approach_transform(r):
    """Kesitin başlangıcı: levhadan 40 m önce, şerit yönünde (yerden biraz yukarıda, düşüp otursun)."""
    x, y, z, yaw = r["approach"]
    return carla.Transform(carla.Location(x, y, z + 0.3), carla.Rotation(yaw=yaw))

def opposite_lane(wp):
    """wp'nin KARŞI yönlü şeridi (yoksa None).
    OpenDRIVE'da yolun iki yönündeki şeritlerin numaraları ters işaretlidir (ör. 1 ve -1).
    Sola doğru şerit şerit ilerliyoruz; numaranın işareti değiştiği an karşı yöne geçmişiz demektir."""
    lane = wp.get_left_lane()
    while lane is not None and lane.lane_type == carla.LaneType.Driving and lane.lane_id * wp.lane_id > 0:
        lane = lane.get_left_lane()                 # hâlâ bizim yönümüzde: bir sola daha
    if lane is None or lane.lane_type != carla.LaneType.Driving or lane.lane_id * wp.lane_id > 0:
        return None
    return lane


def spawn_traffic(world, carla_map, bp_lib, r, rng):
    """Kesitin çevresine trafik koyar: karşı şeritte araçlar, kaldırımda yayalar.
    Dolu bir noktaya denk gelirse o aracı/yayayı atlar (try_spawn_actor None döner).
    Dönüş: (araçlar, yayalar, yayaların yürüyeceği hedefler)."""
    start = carla_map.get_waypoint(carla.Location(*r["approach"][:3]))      # bizim şeridimiz, kesit başı
    car_bps = [b for b in bp_lib.filter("vehicle.*")
               if b.get_attribute("number_of_wheels").as_int() == 4]       # sadece otomobil (bisiklet/motor yok)
    cars = []
    for d in TRAFFIC_CAR_M:
        ahead = start.next(d)                                             # bizim şeritte d metre ileri
        lane = opposite_lane(ahead[0]) if ahead else None
        if lane is None:
            continue
        tf = carla.Transform(lane.transform.location + carla.Location(z=0.5), lane.transform.rotation)
        car = world.try_spawn_actor(rng.choice(car_bps), tf)              # karşı şeridin yönüne bakar
        if car is not None:
            cars.append(car)

    walker_bps = bp_lib.filter("walker.pedestrian.*")
    walkers, targets = [], []
    for d in TRAFFIC_WALKER_M:
        ahead = start.next(d)
        if not ahead:
            continue
        side = carla_map.get_waypoint(ahead[0].transform.location, project_to_road=True,
                                      lane_type=carla.LaneType.Sidewalk)   # en yakın kaldırım
        if side is None:
            continue
        tf = carla.Transform(side.transform.location + carla.Location(z=1.0), side.transform.rotation)
        walker = world.try_spawn_actor(rng.choice(walker_bps), tf)
        if walker is not None:
            walkers.append(walker)
            further = side.next(20) or side.previous(20) or [side]        # kaldırım boyunca 20 m ötesi
            targets.append(further[0].transform.location)
    return cars, walkers, targets


def destroy_traffic(cars, walkers, controllers):
    """Kesit bitince trafiği sil. Yaya yapay zekâsı (controller) önce durdurulmalı, sonra silinir."""
    for c in controllers:
        c.stop()
    for a in controllers + walkers + cars:
        a.destroy()

def flat_dist(loc, pt):
    """Yatay uzaklık (m): yükseklik farkı karışmasın."""
    return math.hypot(loc.x - pt[0], loc.y - pt[1])


# ================================================================ ana akış
def main(argv=None):
    p = argparse.ArgumentParser(description="Sinematik demo videosu çekimi")
    p.add_argument("--model", default="rf_all", help="experiments/models/<ad> (uzantısız)")
    p.add_argument("--gate", default="rf_gate_all", help="kaskad kapısı; 'none' = kapı yok")
    p.add_argument("--gate-tau", type=float, default=0.7)
    p.add_argument("--detector", default="src.image_processing.detect:detect")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--map", default="Town15")
    p.add_argument("--no-reload", action="store_true", help="harita zaten açıksa yeniden yükleme")
    p.add_argument("--route", required=True, help="build_route.py'nin rotası (experiments/configs/demo_route.json)")
    p.add_argument("--seed", type=int, default=42, help="trafik yöneticisinin tohumu (tekrarlanabilirlik)")
    p.add_argument("--skip-orbit", action="store_true", help="1. ve 2. sahneyi atla (kesitleri denemek için)")
    p.add_argument("--traffic", action="store_true",
                   help="her kesitin çevresine trafik koy (DİKKAT: sistem trafikle test edilmedi)")
    p.add_argument("--min-side", type=float, default=20)
    p.add_argument("--min-conf", type=float, default=0.55)
    p.add_argument("--scale", type=float, default=0.4, help="önizleme penceresi boyutu")
    args = p.parse_args(argv)
    route = json.loads(Path(args.route).read_text(encoding="utf-8"))["signs"]

    # Model ve tespiti CARLA'dan önce yükle: hata varsa hemen görünsün
    model, meta = load_model(args.model)
    detect = load_detector(args.detector)
    gate = None
    if args.gate != "none":
        g_model, g_meta = load_model(args.gate)
        gate = (g_model, g_meta["features"])
    print(f"Model: {args.model} · kapı: {args.gate} · tespit: {args.detector}")

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    if not (args.no_reload and world.get_map().name.endswith(args.map)):
        print(f"{args.map} yükleniyor...")
        world = client.load_world(args.map)
    original_settings = world.get_settings()
    tm = client.get_trafficmanager(8000)

    out_dir = OUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    rec = Recorder(out_dir, args.scale)
    traffic = ([], [], [])                       # o anki kesitin (araçlar, yayalar, yaya kontrolcüleri)
    actors = []
    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / FPS
        world.apply_settings(settings)
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(args.seed)

        bp_lib = world.get_blueprint_library()
        vehicle_bp = bp_lib.find("vehicle.tesla.model3")
        vehicle_bp.set_attribute("role_name", "hero")
        # İlk kesitin başlangıcında doğ: yörünge de burada çekilir (kadrajda ilk levha da olabilir)
        vehicle = world.try_spawn_actor(vehicle_bp, approach_transform(route[0]))
        if vehicle is None:
            raise RuntimeError("Başlangıç noktası dolu")
        actors.append(vehicle)
        vehicle.apply_control(carla.VehicleControl(hand_brake=True))   # 1-2. sahnede kıpırdamasın

        cams = {}                                  # ad -> (kamera, kuyruk); o an hangileri çekiyorsa

        def add_cam(name, w, h, tf, parent=None):
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(w))
            bp.set_attribute("image_size_y", str(h))
            bp.set_attribute("fov", str(FOV))      # hepsi aynı FOV: geçişler görünmesin diye
            bp.set_attribute("motion_blur_intensity", "0")     # b0 setiyle aynı
            cam = world.spawn_actor(bp, tf, attach_to=parent) if parent else world.spawn_actor(bp, tf)
            q = queue.Queue()
            cam.listen(q.put)
            actors.append(cam)
            cams[name] = (cam, q)

        def remove_cam(name):
            cam, _ = cams.pop(name)
            cam.stop()
            cam.destroy()
            actors.remove(cam)

        def tick(cine_pose=None):
            """Sinema kamerasını yerleştir → dünyayı bir adım ilerlet → her kameranın karesini al.
            Kamerayı tick'ten ÖNCE koyuyoruz ki bu karenin görüntüsü yeni konumdan çekilsin."""
            if cine_pose is not None:
                tf = to_world(vehicle.get_transform(), cine_pose)
                cams["cine"][0].set_transform(tf)
                spectator.set_transform(tf)        # CARLA penceresi de aynı şeyi göstersin
            frame = world.tick()                   # bu adımın kare numarası
            out = {}
            for name, (_, q) in cams.items():
                img = q.get(timeout=10)
                while img.frame < frame:           # kamera değişiminden kalan eski kareleri atla:
                    img = q.get(timeout=10)        # "det" ve "hd" hep AYNI anı göstermeli
                out[name] = to_bgr(img)
            return out

        spectator = world.get_spectator()
        add_cam("cine", VIDEO_W, VIDEO_H, carla.Transform())   # bağlı değil, yerini biz koyacağız

        # --- 0) Yerleşme: araç doğarken biraz havadan düşer, bunu kaydetmiyoruz
        world.set_weather(preset(WEATHERS[0][0]))
        for _ in range(int(SETTLE_SEC * FPS)):
            tick(orbit_pose(START_ANGLE))

        current = preset(WEATHERS[0][0])
        if not args.skip_orbit:
            # --- 1) Yörünge: her hava için TURN_DEG kadar dönüş; dönüş hiç durmadan devam eder
            rec.scene("1 - yörünge")
            n_part, n_blend = int(TURN_SEC * FPS), int(BLEND_SEC * FPS)
            prev = current
            for k, (name, label) in enumerate(WEATHERS):
                target = preset(name)
                for i in range(n_part):
                    if i <= n_blend:
                        world.set_weather(lerp_weather(prev, target, i / n_blend))
                    angle = START_ANGLE + TURN_DEG * (k + i / n_part)   # k. parçanın i. karesi
                    frames = tick(orbit_pose(angle))
                    rec.add(put_texts(frames["cine"], [
                        (label, (60 * S, VIDEO_H - 120 * S), FONT_BIG, fade(i / FPS, TURN_SEC))]))
                prev = target
            current = prev

            # --- 2) Uçuş: yörünge aracın arkasında (180°) bitti; oradan tespit kamerasına süzül
            rec.scene("2 - uçuş")
            start, n_fly = orbit_pose(START_ANGLE + TOTAL_TURN), int(FLY_SEC * FPS)
            for i in range(n_fly + 1):
                # Uçarken hava da ilk kesitin havasına geçsin: uçuşla ilk kesit arasında kesme yok
                world.set_weather(lerp_weather(current, preset(WEATHERS[0][0]), i / n_fly))
                rec.add(tick(lerp_pose(start, DET_POSE, smoothstep(i / n_fly)))["cine"])
        # Kamera değişimi: sinema kamerası gider, tespit kamerasının yerine iki kamera gelir
        det_tf = carla.Transform(carla.Location(x=DET_X, z=DET_Z))
        remove_cam("cine")
        add_cam("det", IMG_W, IMG_H, det_tf, parent=vehicle)       # hattın gördüğü
        add_cam("hd", VIDEO_W, VIDEO_H, det_tf, parent=vehicle)    # videoya giren
        box_scale = VIDEO_W / IMG_W

        # --- 3) Tespit kesitleri: her levha için bir kesit; k. kesit WEATHERS'ın k. havasında.
        # (Yörüngeli de --skip-orbit'li de aynı eşleşme: denemede gördüğün, son videoda göreceğindir.)
        weathers = WEATHERS
        total_ms, n_frames = 0.0, 0
        for k, r in enumerate(route):
            w_name, w_label = weathers[k % len(weathers)]
            cls_name = SINIF_ADLARI[r["cls"]]
            rec.scene(f"3.{k + 1} - {cls_name} ({w_label})")
            world.set_weather(preset(w_name))

            # Hazırlık (kaydedilmez): otopilotu kapat, aracı levhanın önüne ışınla, yere otursun.
            # İlk kesitte araç zaten orada (yörünge/uçuş oradaydı), ışınlamaya gerek yok.
            vehicle.set_autopilot(False, tm.get_port())
            if k > 0:
                vehicle.set_transform(approach_transform(r))
                vehicle.set_target_velocity(carla.Vector3D(0, 0, 0))   # önceki kesitin hızı kalmasın
            if args.traffic:
                # Her kesitte aynı tohum: aynı kesit hep aynı trafikle çekilir (tekrarlanabilir)
                cars, walkers, targets = spawn_traffic(world, world.get_map(), bp_lib, r,
                                                       random.Random(args.seed + k))
                ctrl_bp = bp_lib.find("controller.ai.walker")
                controllers = [world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w) for w in walkers]
                traffic = (cars, walkers, controllers)
                print(f"   trafik: {len(cars)} araç, {len(walkers)} yaya")
            for _ in range(5):
                tick()
            if args.traffic:
                # Yerleşme karelerinden SONRA başlat: yaya kontrolcüsü dünyaya bir tick sonra katılır
                for car in cars:
                    car.set_autopilot(True, tm.get_port())
                for c, target in zip(controllers, targets):
                    c.start()
                    c.go_to_location(target)
                    c.set_max_speed(WALKER_SPEED)
            # Duruştan başlamasın: aracı şerit yönünde CLIP_SPEED hızla it, sonra otopilota ver.
            # Otopilota tek hedef veriyoruz: levhayı geçtikten sonraki nokta (tek yönlü şeritte).
            yaw = math.radians(r["approach"][3])
            vehicle.set_target_velocity(carla.Vector3D(CLIP_SPEED * math.cos(yaw), CLIP_SPEED * math.sin(yaw), 0))
            vehicle.set_autopilot(True, tm.get_port())
            tm.set_path(vehicle, [carla.Location(*r["after"])])

            seen = {}                                   # bu kesitte hangi sınıf kaç karede bulundu
            n_fade = int(FADE_SEC * FPS)
            for i in range(int(CLIP_MAX_SEC * FPS)):
                frames = tick()
                spectator.set_transform(cams["det"][0].get_transform())
                preds, n_cand, t = run_frame(frames["det"], [], detect, model, meta["features"],
                                             args.min_side, args.min_conf, gate=gate, gate_tau=args.gate_tau)
                ms = sum(t.values())                    # süre sadece hattın kendisi (HD çizim dahil değil)
                total_ms, n_frames = total_ms + ms, n_frames + 1
                for pr in preds:
                    seen[pr["cls"]] = seen.get(pr["cls"], 0) + 1
                vis = draw(frames["hd"], scale_preds(preds, box_scale), [])
                vis = put_texts(vis, [
                    (w_label, (24 * S, 16 * S), FONT_SMALL, 1.0),
                    (f"İşlem süresi: {ms:4.0f} ms  ({1000 / max(ms, 1e-3):3.0f} FPS)", (-24 * S, 16 * S), FONT_SMALL, 1.0),
                    (f"Tespit edilen levha: {len(preds)}", (-24 * S, 48 * S), FONT_SMALL, 1.0),
                ])
                if k > 0 and i < n_fade:                # ışınlanmayı siyahtan açılarak gizle
                    vis = cv2.convertScaleAbs(vis, alpha=i / n_fade)
                rec.add(vis)
                if flat_dist(vehicle.get_location(), r["after"]) < CLIP_END_M:
                    break                               # levhayı geçtik: kesit bitti
            destroy_traffic(*traffic)                   # bir sonraki kesitte yeni trafik
            traffic = ([], [], [])
            found = ", ".join(f"{SINIF_ADLARI[c]} {n}" for c, n in sorted(seen.items())) or "hiçbir şey"
            print(f"   {i + 1} kare · hedef: {cls_name} · tespit edilen (kare): {found}")
        print(f"Tespit kesitleri: ortalama işlem süresi {total_ms / max(n_frames, 1):.1f} ms")

    except StopRecording:
        print("q: çekim durduruldu.")
    finally:
        rec.close()
        destroy_traffic(*traffic)                       # yarıda kesildiyse (q, hata) trafik kalmasın
        tm.set_synchronous_mode(False)
        world.apply_settings(original_settings)
        for actor in reversed(actors):
            if isinstance(actor, carla.Sensor):
                actor.stop()
            actor.destroy()
        print(f"\n{rec.n} kare ({rec.n / FPS:.1f} sn) → {out_dir}")
        print("Yüksek kaliteli video için (ffmpeg kuruluysa):")
        print(f'  ffmpeg -framerate {FPS} -i "{out_dir / "frames" / "%05d.jpg"}" '
              f'-c:v libx264 -crf 18 -pix_fmt yuv420p "{out_dir / "demo.mp4"}"')


if __name__ == "__main__":
    main()