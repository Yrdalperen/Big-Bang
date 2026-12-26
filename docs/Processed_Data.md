# İşlenmiş Veri (data/processed) – Levha Kesitleri

> Ham veri setindeki (`data/raw`) etiketli levhaların kesilmiş hali. Özellik çıkarımı (HOG, renk histogramı, şekil) ve sınıflandırma (SVM / RF / KNN) bu kesitlerle çalışır.
> Ham veri seti için bkz. [Dataset_Kullanim.md](Dataset_Kullanim.md).

---

## 1. Nasıl üretilir?

Önce ham veri setini Drive'dan (`Big Bang/data/raw.zip`) indirip `data/raw/` altına açın. Sonra proje kök klasöründe:

```
.\run crops
```

(Aynı komutun uzun hali: `.venv\Scripts\python.exe -m src.feature_extraction.extract_crops`. Seçenekler ikisinde de aynıdır, ör. `.\run crops --sessions Town15_ClearNoon_b0_*`.)

| Seçenek | Ne yapar |
|---|---|
| (yok) | `data/raw` içindeki bütün oturumları işler |
| `--sessions Town15_ClearNoon_b0_*` | Sadece bu desene uyan oturumları işler |
| `--size 64 64` | Kesitleri kaydetmeden önce bu boyuta getirir (varsayılan: orijinal boyut) |
| `--overwrite` | Daha önce işlenmiş oturumları yeniden işler (normalde atlanır) |

Kod: `src/feature_extraction/extract_crops.py`. Kesme ve okuma işi `preprocess.py` içindeki `crop()` ve `read_image()` fonksiyonlarıyla yapılır.

## 2. Klasör yapısı

Klasör adları **ham oturumla birebir aynıdır** (`{harita}_{hava}_b{blur}_{tarih_saat}`). Böylece bir kesitin hangi harita, hava ve blur ayarından geldiği klasör adından okunur.

```
data/processed/
└── Town15_CloudyNoon_b0_20261204_230729/   ← data/raw'daki oturumla aynı ad
    ├── meta.json        ← ham oturumdan kopya (harita, hava, blur, spawn...)
    ├── crops.json       ← her kesitin etiketi
    └── crops/
        ├── 004512_0.png ← {kare numarası}_{o karedeki levha sırası}.png
        ├── 004512_1.png
        └── ...
```

- Kesitler **kayıpsız PNG** olarak, **orijinal boyutunda** saklanır (uzak levha ~15 px, yakın levha 200+ px).
- `NNNNNN_i.png` adı ham veriyle eşleşir: `rgb/NNNNNN.jpg` karesindeki `labels/NNNNNN.json` → `signs[i]`.

## 3. crops.json

```json
[
  {
    "file": "004512_0.png",
    "frame": 4512,
    "cls": 2,
    "name": "yol_ver",
    "key": "yol_ver@-45.2,120.7,1.8",
    "box": [812, 301, 851, 342],
    "distance": 23.6,
    "cos": 0.91,
    "occlusion": 0.0
  }
]
```

Alanlar ham etiketle aynıdır (anlamları için Dataset_Kullanim.md Bölüm 4). CARLA içi `id` / `obj` alanları alınmaz, çünkü kalıcı değildir.

## 4. Kullanım (özellik çıkarımı)

```python
import json
from pathlib import Path
from src.feature_extraction.preprocess import preprocess, read_image

for session in Path("data/processed").iterdir():
    if not (session / "crops.json").exists():
        continue
    meta = json.loads((session / "meta.json").read_text(encoding="utf-8"))
    for rec in json.loads((session / "crops.json").read_text(encoding="utf-8")):
        img = read_image(session / "crops" / rec["file"])   # cv2.imread yerine (Türkçe karakterli yollar)
        gray = preprocess(img, color_space="gray")         # (64, 64) float32, 0-1  -> HOG
        hsv = preprocess(img, color_space="hsv")           # (64, 64, 3) float32    -> renk histogramı
        # rec["cls"] etiket, rec["key"] train/test ayrımı için grup
```

`preprocess()`: kesiti 64×64'e getirir (küçültürken INTER_AREA, büyütürken INTER_LINEAR), BGR / gri / HSV'ye çevirir ve 0–1 arasına normalize eder.

## 5. Kurallar

1. **Train / val / test ayrımı ortak dosyadan gelir: `experiments/configs/split_v1.json`.** Ayrım levha kimliğine (`key`) göredir: aynı levha birçok karede ve 6 sette göründüğü için hep aynı parçada kalır. Yeni ayrım üretilmez; herkes bu dosyayı kullanır (`src/machine_learning/dataset_index.py` → `load_split`). Parametre ayarı sadece train + val ile yapılır, test'e bakılmaz.
2. `data/processed` `.gitignore`'dadır, **git'e eklenmez**. Ekip içinde Drive'daki `Big Bang/data/processed.zip` dosyasıyla paylaşılır; `data/processed/` altına açılınca düzen ham verideki `data/raw` ile aynıdır.
3. Ham veri değişirse (yeni sürüm) kesitler `--overwrite` ile yeniden üretilir; elle düzenlenmez.

## 6. Test

- `preprocess()` CARLA'dan alınan 433 gerçek kesitte (5 sınıf, 15–254 px) hatasız çalıştı; bütün çıktılar 64×64, float32, 0–1.
- `extract_crops` örnek bir oturumda denendi: klasör/dosya adları, `crops.json`, `--size`, `--overwrite` ve oturum bulunamama durumu.
- Gözlem: 15 px civarı kesitler 64×64'e büyütülünce çok bulanık. Bu yüzden ekip kuralı: **kısa kenarı 20 px'ten küçük kesitler eğitime alınmaz** (`train_experiment` ve `train_model`'de `--min-side` varsayılanı 20; daha küçükleri ölçmek için ör. `--min-side 10` verilir).
