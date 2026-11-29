"""
CARLA hava durumu test aracı
Çalıştırma: python main.py weather
- Bir araç autopilot ile dolaşır, ön kameradan canlı görüntü gösterilir.
- Klavyeden hava durumunu anında değiştirebilirsin.

TUŞLAR (OpenCV penceresi seçiliyken):
  1-9   : Hazır hava durumları (listeye bak)
  n     : Sıradaki hazır hava durumu
  [ / ] : Güneşi alçalt / yükselt (10 derece)  -> negatif = gece
  r     : Yağmuru artır (%10, 100'den sonra 0'a döner)
  f     : Sisi artır   (%10, 100'den sonra 0'a döner)
  c     : Bulutu artır (%10, 100'den sonra 0'a döner)
  q     : Çıkış (hava durumu eski haline döner)
"""
import queue
import random

import carla
import cv2
import numpy as np

# Hazır hava durumları: (ekranda görünecek ad, CARLA ön ayarı)
HAZIR_AYARLAR = [
    ("Acik - Oglen",          carla.WeatherParameters.ClearNoon),
    ("Bulutlu - Oglen",       carla.WeatherParameters.CloudyNoon),
    ("Islak - Oglen",         carla.WeatherParameters.WetNoon),
    ("Hafif Yagmur - Oglen",  carla.WeatherParameters.SoftRainNoon),
    ("Siddetli Yagmur",       carla.WeatherParameters.HardRainNoon),
    ("Acik - Gun Batimi",     carla.WeatherParameters.ClearSunset),
    ("Yagmurlu - Gun Batimi", carla.WeatherParameters.HardRainSunset),
    ("Acik - Gece",           carla.WeatherParameters.ClearNight),
    ("Yagmurlu - Gece",       carla.WeatherParameters.HardRainNight),
]


def hava_bilgisi(h):
    """Hava parametrelerini ekrana yazılacak kısa satırlara çevirir."""
    return [
        f"Gunes acisi: {h.sun_altitude_angle:6.1f}",
        f"Bulut: {h.cloudiness:5.1f}  Yagmur: {h.precipitation:5.1f}",
        f"Sis: {h.fog_density:5.1f}  Islaklik: {h.wetness:5.1f}",
    ]


ANA_HARITA = "Town10HD_Opt"


def main(argv=None):  # argv: main.py ile uyum için (kullanılmıyor)
    client = carla.Client("localhost", 2000)
    client.set_timeout(60.0)  # harita yükleme uzun sürebilir

    # Ana harita: Town10HD (CARLA'nın varsayılan şehir haritası)
    world = client.get_world()
    if not world.get_map().name.endswith(ANA_HARITA):
        print(f"{ANA_HARITA} yükleniyor...")
        world = client.load_world(ANA_HARITA)
    client.set_timeout(10.0)
    bp_lib = world.get_blueprint_library()

    # Çıkışta geri yüklemek için mevcut havayı sakla
    orijinal_hava = world.get_weather()

    # --- Araç + autopilot ---
    arac = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"),
                             random.choice(world.get_map().get_spawn_points()))
    tm = client.get_trafficmanager(8000)
    arac.set_autopilot(True, tm.get_port())

    # --- Ön kamera ---
    kamera_bp = bp_lib.find("sensor.camera.rgb")
    kamera_bp.set_attribute("image_size_x", "960")
    kamera_bp.set_attribute("image_size_y", "540")
    kamera_bp.set_attribute("fov", "90")
    kamera = world.spawn_actor(kamera_bp,
                               carla.Transform(carla.Location(x=1.5, z=2.4)),
                               attach_to=arac)
    kuyruk = queue.Queue()
    kamera.listen(kuyruk.put)

    # Başlangıç: ilk hazır ayar
    secili = 0
    ad = HAZIR_AYARLAR[secili][0]
    world.set_weather(HAZIR_AYARLAR[secili][1])

    print(__doc__)
    try:
        while True:
            goruntu = kuyruk.get(timeout=5.0)
            # Kuyrukta birikmiş eski kareler varsa atla, en yenisini göster
            while not kuyruk.empty():
                goruntu = kuyruk.get_nowait()

            dizi = np.frombuffer(goruntu.raw_data, dtype=np.uint8)
            bgr = dizi.reshape((goruntu.height, goruntu.width, 4))[:, :, :3].copy()

            # Ekrana bilgi yaz
            satirlar = [ad] + hava_bilgisi(world.get_weather())
            for i, satir in enumerate(satirlar):
                y = 30 + i * 28
                cv2.putText(bgr, satir, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 0), 4)          # siyah gölge
                cv2.putText(bgr, satir, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 255), 2)    # beyaz yazı

            cv2.imshow("Hava Durumu Testi", bgr)
            tus = cv2.waitKey(1) & 0xFF
            if tus == 255:          # tuşa basılmadı
                continue
            if tus == ord("q"):
                break

            hava = world.get_weather()

            # 1-9: hazır ayarlar
            if ord("1") <= tus <= ord(str(len(HAZIR_AYARLAR))):
                secili = tus - ord("1")
                ad, hava = HAZIR_AYARLAR[secili]
            elif tus == ord("n"):
                secili = (secili + 1) % len(HAZIR_AYARLAR)
                ad, hava = HAZIR_AYARLAR[secili]
            # Manuel ayarlar
            elif tus == ord("]"):
                hava.sun_altitude_angle = min(90, hava.sun_altitude_angle + 10)
                ad = "Ozel ayar"
            elif tus == ord("["):
                hava.sun_altitude_angle = max(-90, hava.sun_altitude_angle - 10)
                ad = "Ozel ayar"
            elif tus == ord("r"):
                hava.precipitation = (hava.precipitation + 10) % 110
                hava.precipitation_deposits = hava.precipitation  # su birikintisi
                hava.wetness = hava.precipitation                  # yol ıslaklığı
                ad = "Ozel ayar"
            elif tus == ord("f"):
                hava.fog_density = (hava.fog_density + 10) % 110
                ad = "Ozel ayar"
            elif tus == ord("c"):
                hava.cloudiness = (hava.cloudiness + 10) % 110
                ad = "Ozel ayar"
            else:
                continue

            world.set_weather(hava)

    finally:
        kamera.stop()
        kamera.destroy()
        arac.destroy()
        world.set_weather(orijinal_hava)
        cv2.destroyAllWindows()
        print("Temizlendi, hava durumu eski haline döndü.")


if __name__ == "__main__":
    main()