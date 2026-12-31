# Traffic Sign Detection in CARLA 0.9.16 Simulation

[English](README.md) | **Türkçe**

CARLA 0.9.16 simülatöründe, **derin öğrenme kullanmadan**, yalnızca klasik görüntü işleme ve makine öğrenmesiyle trafik levhası tespiti ve sınıflandırması.

Ostim Teknik Üniversitesi, Yapay Zeka Mühendisliği, Görüntü İşleme ve Makine Öğrenmesi dersi final projesi.

## Sınıflar

| No | Sınıf | Açıklama |
|---|---|---|
| 0 | levha değil | Tespitin bulduğu ama levha olmayan adaylar |
| 1 | dur | STOP levhası |
| 2 | yol_ver | Yol ver |
| 3 | hiz_30 | 30 km/s hız sınırı |
| 4 | yaya_gecidi | Yaya geçidi |
| 5 | kasis | Kasis |

Kullanılan haritalar: Town15 ve Town07.

## Sistem nasıl çalışır?

```
Kamera karesi (1280x720)
  1. Tespit        HSV renk maskeleri, kenar, MSER, gri maske + geometrik filtreler -> aday kutular
  2. Kapı          Ucuz model (HSV + Random Forest): "levha değil" adaylarının çoğunu eler
  3. Öznitelik     HOG (1764) + HSV histogramı (32)
  4. Sınıflandırma Random Forest (300 ağaç), güven eşiği 0,55
  5. NMS           Aynı levhaya ait üst üste kutuları teke indirir
```

Kapı adımı, pahalı HOG hesabının yalnızca umut vadeden adaylarda yapılmasını sağlar.

## Sonuçlar

Eşik 0,55 ile, altı hava/blur koşulunun tamamında:

| Ölçüt | Doğrulama | Test (tek sefer) |
|---|---|---|
| F1 | 0,916 | **0,878** |
| Precision | 0,944 | **0,959** |
| Recall | 0,890 | **0,809** |

- Ayrım kareye göre değil **levha kimliğine göre** yapıldı: aynı levha hem eğitimde hem testte bulunmaz.
- Testte eşleşen kutularda sınıflar birbirine karışmadı. Hataların çoğu, yaklaşık 25 px boyutundaki uzak levhaların kaçırılmasıdır.
- Süre: kare başına ortalama yaklaşık 44 ms (%95: 65 ms). Canlıda 16-19 FPS (geliştirme bilgisayarında).

## Kurulum (Windows)

Gereksinimler:

- CARLA 0.9.16 (Town07 ve Town15 haritaları; kurulumunuzda yoksa AdditionalMaps paketi)
- **Python 3.12** (`carla==0.9.16` paketi için; 3.13 ve üstü çalışmaz)

```powershell
git clone https://github.com/Yrdalperen/Traffic-Sign-Detection-in-CARLA-9.16-Simulation.git
cd Traffic-Sign-Detection-in-CARLA-9.16-Simulation
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Veri ve modeller

Veri seti ve eğitilmiş modeller boyutları nedeniyle depoda **yoktur**.

1. [Google Drive klasöründen](https://drive.google.com/drive/folders/1Dd2YsUB-2eX2xHf8tXrHitZ9wlvSnjKC) `raw.zip` dosyasını indirin (7,9 GB, 282 oturum).
2. Zip'i `data/raw/` altına açın; her oturum klasörü doğrudan `data/raw/` içinde olmalı.
3. Modelleri üretin (CARLA gerekmez):

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\scripts\run_allcond.ps1
```

Bu betik sırayla "levha değil" örneklerini üretir, `rf_all` ve `rf_gate_all` modellerini eğitir ve doğrulama kümesinde uçtan uca ölçüm yapar. Modeller `experiments/models/` altına kaydedilir.

## Canlı çalıştırma

Önce `CarlaUE4.exe`'yi başlatın, sonra proje kök klasöründe:

```powershell
.\run live --model rf_all --detector src.image_processing.detect:detect --gate rf_gate_all --gate-tau 0.7 --min-conf 0.55 --map Town15 --spawn 169
```

- `q`: çıkış, `s`: ekran görüntüsü
- `--record demo.mp4`: videoyu `experiments/results/live/` altına kaydeder
- `--weather HardRainNoon`: hava durumunu değiştirir
- `--traffic 30`: ortama başka araçlar ekler

## Test sonucunu yeniden üretme

```powershell
.venv\Scripts\python.exe -m src.integration.pipeline --model rf_all --detector src.image_processing.detect:detect --gate rf_gate_all --gate-tau 0.7 --min-conf 0.55 --part test --step 5 --tag test
```

Sonuçlar `experiments/results/pipeline/test/summary.json` dosyasına yazılır. Süreler bilgisayara göre değişir.

## Birim testleri

```powershell
.venv\Scripts\python.exe -m unittest discover -s test -v
.venv\Scripts\python.exe -m test.test_hog
.venv\Scripts\python.exe -m test.test_shape
```

## Diğer komutlar

| Komut | Ne yapar |
|---|---|
| `.\run` | Komut listesini gösterir |
| `.\run map --map Town15` | Harita ve başlangıç noktaları |
| `.\run weather` | Hava durumu deneme aracı |
| `.\run signs --all` | Levha envanteri |
| `.\run collect --help` | Veri toplama |
| `.\run coverage` | Levha kapsama ölçümü |
| `.\run crops` | Levha kesitlerini `data/processed/` altına çıkarır |
| `.\run demo --route experiments/configs/demo_route.json` | Sinematik demo videosu |

## Klasör yapısı

```
src/
  simulation/          CARLA'dan veri toplama ve otomatik etiketleme
  image_processing/    Levha adayı tespiti
  feature_extraction/  HOG, HSV, şekil öznitelikleri
  machine_learning/    SVM, Random Forest, KNN ve deneyler
  evaluation/          Precision, recall, F1, eşik analizi
  integration/         Uçtan uca hat, model eğitimi, canlı tespit
  demo/                Sinematik demo videosu
experiments/           Ayarlar, veri ayrımı ve deney betikleri
docs/                  Ayrıntılı dokümanlar
test/                  Birim testleri
```

## Sınırlılıklar

- Uzaktaki küçük levhalar (yaklaşık 25 px) kaçabiliyor; en düşük test recall'u kasis (0,619) ve yaya geçidi (0,758) sınıflarında.
- Canlıda 30 levhası zaman zaman kareler arasında kopuyor.
- Veri trafiksiz ortamda toplandı; gece koşulu yok.
- Sistem yalnızca simülasyon görüntüleriyle eğitildi; gerçek dünya görüntülerinde denenmedi.

## Ekip

| Üye | Sorumluluk |
|---|---|
| Alperen Yardımcı (ekip lideri) | Simülasyon, veri, değerlendirme, entegrasyon |
| Kaan Bekir Aktürk | Görüntü işleme (tespit) |
| Ada Nazlı Keski | Öznitelik çıkarımı |
| Ceren Çoban | Makine öğrenmesi (sınıflandırma) |

## Dokümantasyon

- [Projeye başlangıç](docs/Onboarding.md)
- [Proje özeti](docs/Project_Overview.md)
- [Proje yapısı](docs/Project_Structure.md)
- [Sınıflar](docs/Dataset_Classes.md)
- [Veri planı](docs/Dataset_Plan.md)
- [Veri seti kullanımı](docs/Dataset_Kullanim.md)
- [İşlenmiş veri](docs/Processed_Data.md)
- [Tespit yöntemleri](docs/Traffic_Sign_Detection_Methods.md)
- [Aday filtrelerinin gerekçeleri](experiments/configs/image_processing_rationale.md)
- [Öznitelik yöntemleri](docs/Feature_Extraction_Methods.md)
- [Sınıflandırma deneyleri](docs/Classification_Experiments.md)
