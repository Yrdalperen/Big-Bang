# Proje Yapısı ve Çalışma Kuralları

Bu doküman projedeki klasörlerin ne işe yaradığını, kodun nasıl çalıştırıldığını ve
ekip olarak hangi kurallara uyduğumuzu anlatır. Yeni bir klasör/komut eklendiğinde güncellenir.

## 1. Sistem akışı ve klasörler

Sistem iki aşamalıdır: önce **tespit** (levha olabilecek bölgeleri bulmak), sonra
**sınıflandırma** (bulunan bölgenin hangi levha olduğuna karar vermek).

```
CARLA kamera ─► image_processing ─► feature_extraction ─► machine_learning ─► sonuç
 (simulation)      (aday bölgeler)      (HOG, renk, şekil)     (SVM / RF / KNN)
                                     evaluation: her aşamayı ground truth ile ölçer
                                     integration: hepsini canlı döngüde birleştirir
```

## 2. Klasör ağacı

```
BİG BANG/
├── main.py                 # Tek giriş noktası: python main.py <komut>
├── requirements.txt        # Python paketleri (herkes aynı sürümleri kurar)
├── README.md               # Kurulum ve hızlı başlangıç
├── docs/                   # Proje dokümanları (bu dosya, Project_Overview.md, rapor notları)
├── src/                    # TÜM asıl kod burada
│   ├── simulation/         # CARLA bağlantısı, araç/kamera, hava durumu, veri toplama, ground truth
│   ├── image_processing/   # Faz 4 - HSV dönüşümü, renk maskesi, morfoloji, kontur, şekil analizi, ROI
│   ├── feature_extraction/ # Faz 3 - HOG, renk histogramı, geometrik özellikler
│   ├── machine_learning/   # Faz 3 - SVM, Random Forest, KNN eğitimi, kaydetme/yükleme
│   ├── evaluation/         # Faz 6 - Accuracy, Precision, Recall, F1, Confusion Matrix, IoU, FPS
│   └── integration/        # Faz 5 - Tespit + sınıflandırmayı CARLA'da canlı çalıştıran döngü
├── data/                   # Veri (görüntüler git'e konmaz, ekip içinde ayrıca paylaşılır)
│   ├── raw/                # CARLA'dan gelen ham görüntüler + ham ground truth
│   ├── annotations/        # Etiket dosyaları (bounding box, sınıf, hava/ışık koşulu)
│   └── processed/          # Kırpılmış, boyutlandırılmış levha görüntüleri (eğitim seti)
├── experiments/
│   ├── configs/            # Her deneyin ayarları (harita, hava, çözünürlük, model parametreleri)
│   └── results/            # Deney çıktıları: tablolar, grafikler, CSV'ler
├── notebooks/              # Jupyter denemeleri, görselleştirme (kalıcı kod src/'ye taşınır)
└── test/                   # Fonksiyonların küçük testleri
```

## 3. Mevcut komutlar

| Komut | Dosya | Ne yapar |
|---|---|---|
| `python main.py map [--map Town10HD]` | `src/simulation/map_viewer.py` | Haritayı yükler, yolları ve başlangıç noktalarını çizer |
| `python main.py weather` | `src/simulation/weather_tester.py` | Autopilot araçla canlı kamera, hava durumunu klavyeden değiştirir |
| `python main.py signs [--all] [--map X] [--show]` | `src/simulation/list_traffic_signs.py` | Haritalardaki levhaları sayar, `experiments/results/sign_inventory.csv` üretir |

Her komutun seçenekleri: `python main.py <komut> --help`

## 4. Kod kuralları

1. **Asıl kod `src/` altında yazılır.** `main.py` sadece yönlendirici; içine iş mantığı yazılmaz.
2. **Her çalıştırılabilir araçta `main(argv=None)` fonksiyonu olur** ve `main.py` içindeki
   `COMMANDS` sözlüğüne bir satır olarak eklenir.
3. **Her zaman proje kök klasöründen çalıştırılır** (`python main.py ...`). Dosya yolları köke göredir.
4. **Modüller birbirini tam yolla çağırır:** `from src.feature_extraction.hog import extract_hog`
5. **Sabit sayılar koda gömülmez,** deney ayarları `experiments/configs/` içinde tutulur.
6. **Notebook'ta işe yarayan kod** fonksiyon haline getirilip `src/` altına taşınır.
7. Dosya/fonksiyon adları İngilizce ve `snake_case`; açıklamalar ve yorumlar Türkçe olabilir.

## 5. Veri kuralları

- Eğitim ve test verisi **farklı harita / oturum / koşullardan** ayrılır (veri sızıntısını önlemek için).
- CARLA ground truth (bounding box, semantic segmentation) **yalnızca etiketleme ve değerlendirmede**
  kullanılır; tespit algoritmasının girdisi asla değildir.
- Her görüntünün yanında hangi harita, hava durumu, ışık koşulu ve kamera ayarıyla çekildiği kaydedilir.

## 6. Git kuralları

- `.venv/` ve `__pycache__/` git'e gönderilmez (`.gitignore`'da).
- Küçük ve anlamlı commit'ler: `feat: HSV kırmızı maske eklendi`, `fix: ...`, `docs: ...`
- Başkasının modülünde değişiklik yapmadan önce haber verilir.

## 7. Görev dağılımı

| Üye | Sorumlu olduğu modül(ler) |
|---|---|
| Alperen Yardımcı (yönetici) | Koordinasyon, `integration/`, rapor |
| Üye 2 | `simulation/` - veri toplama ve ground truth |
| Üye 3 | `image_processing/` - tespit |
| Üye 4 | `feature_extraction/` + `machine_learning/` |
| (ortak) | `evaluation/` - deneyler ve metrikler |
