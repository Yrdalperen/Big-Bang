r"""
BİG BANG - CARLA Trafik Levhası Tespit ve Tanıma
Projenin tek giriş noktası. Her araç bir alt komutla çalışır.

Kullanım:
  .\run <komut> [seçenekler]
  .\run <komut> --help      # o komutun seçeneklerini gösterir

  (venv aktifse "python main.py <komut>" da çalışır)

Komutlar:
  map      Haritayı yükler, yolları ve başlangıç noktalarını çizer
  weather  Autopilot araçla canlı kamera, hava durumunu klavyeden değiştir
  signs    Haritalardaki trafik levhalarını listeler (Faz 0)
  collect  Town15'te araç sürer, kamera görüntülerini kaydeder (Faz 1)
  coverage Hangi levhalar görüldü, eksikler için hangi noktalardan çekilmeli
  live     CARLA'da canlı tespit ve sınıflandırma (kutular ekranda)
  crops    data/raw oturumlarından levha kesitlerini data/processed'e çıkarır (Faz 3)
  demo     Sinematik demo videosu (yörünge + hava + tespit)

  

Yeni bir faz eklendikçe (veri toplama, eğitim, canlı tespit...) buraya
yeni bir komut eklenir. Asıl kod her zaman src/ altında durur.
"""
import importlib
import sys

# komut adı -> (modül yolu, kısa açıklama)
COMMANDS = {
    "map":     ("src.simulation.map_viewer",         "Harita görüntüleyici"),
    "weather": ("src.simulation.weather_tester",     "Hava durumu test aracı"),
    "signs":   ("src.simulation.list_traffic_signs", "Levha envanteri (Faz 0)"),
    "collect": ("src.simulation.collect_data",       "Veri toplama (Faz 1)"),
    "routes":  ("src.simulation.find_routes",        "Levha sınıfı için başlangıç noktası arar (Faz 1)"),
    "coverage":("src.simulation.coverage",           "Levha kapsama ölçümü ve çekim planı (Faz 1)"),
    "tojpg":   ("src.simulation.to_jpg",             "PNG oturumlarını JPEG'e çevirir (tek seferlik)"),
    "live":    ("src.integration.live",              "Canlı tespit: CARLA'da hattı çalıştırır, kutuları gösterir"),
    "crops":   ("src.feature_extraction.extract_crops", "Levha kesitlerini çıkarır (Faz 3)"),
    "demo":    ("src.demo.record_demo",              "Sinematik demo videosu çekimi (Faz 6)"),
}


def print_help():
    print(__doc__)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print_help()
        return

    command, rest = sys.argv[1], sys.argv[2:]
    if command not in COMMANDS:
        print(f"Bilinmeyen komut: {command}\n")
        print_help()
        sys.exit(1)

    module = importlib.import_module(COMMANDS[command][0])

    # Kural: her aracın main(argv) fonksiyonu olur, kalan argümanları alır.
    module.main(rest)


if __name__ == "__main__":
    main()