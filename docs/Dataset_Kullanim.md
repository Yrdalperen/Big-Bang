# BİG BANG Veri Seti v1 – Kullanım Kılavuzu

> CARLA 0.9.16 ile üretilmiş trafik levhası veri seti. Derin öğrenme yok: bu veri, klasik görüntü işleme (HSV, kontur, şekil) ve klasik ML (SVM, RF, KNN) adımlarımızın eğitim ve test verisidir.

**İndirme:** [Google Drive – BİG BANG data](https://drive.google.com/drive/folders/1Dd2YsUB-2eX2xHf8tXrHitZ9wlvSnjKC) → `raw.zip` (7,9 GB, 6 setin hepsi, 282 oturum)
Zip'i açınca `data/raw/` klasörünün içine koyun. Bu klasör `.gitignore`'da, **asla git'e eklemeyin.**

---

## 1. Özet

| Özellik | Değer |
|---|---|
| Haritalar | Town15 (29 rota), Town07 (18 rota) |
| Oturum | 282 (6 set × 47 rota) |
| Görüntü | ~28.200 (oturum başına 100) |
| Çözünürlük | 1280 × 720, FOV 90° |
| Format | JPEG, kalite 95 |
| Trafik | Yok (sadece bizim araç) |
| Etiket sürümü | `label_version = 2` |

## 2. Setler

Her set, **aynı 47 rotayı** sürer. Simülasyon deterministik olduğu için aynı spawn + seed = aynı yol, aynı levhalar. Sadece ortam değişir.

| Set | Hava | Motion blur | Amaç |
|---|---|---|---|
| Temel | ClearNoon | 0 | Ana eğitim seti |
| Blur deneyi | ClearNoon | 0.45 | Temel setle **kare kare eşleşik**. Blur'un etkisini ölçmek için |
| Bulutlu | CloudyNoon | 0 | Düz ışık, soluk renkler |
| Islak | WetNoon | 0 | Islak yol, yansımalar |
| Yağmur | HardRainNoon | 0 | En zor koşul: karanlık, yağmur |
| Gün batımı | ClearSunset | 0 | Turuncu ışık, ters ışık, renk kayması |

Gece seti **yok**: çok karanlık çıktı, farlar eklenince ileride yapılacak.

## 3. Sınıflar

Etiketlerdeki `cls` alanı:

| cls | Ad | Not |
|---|---|---|
| 1 | dur | STOP levhası |
| 2 | yol_ver | YIELD levhası |
| 3 | hiz_30 | Hız sınırı 30 |
| 4 | yaya_gecidi | Sadece Town15 |
| 5 | kasis | Sadece Town15 |

`0 = levha değil` sınıfı etiketlerde yok. Bunu tespit adımının ürettiği yanlış adaylardan (ya da levhasız bölgelerden) biz üreteceğiz. Ayrıntılar `Dataset_Classes.md`'de.

## 4. Klasör yapısı

```
data/raw/
└── Town15_CloudyNoon_b0_20261204_230729/     ← {harita}_{hava}_b{blur}_{tarih_saat}
    ├── meta.json        ← oturum ayarları
    ├── rgb/
    │   ├── 004512.jpg   ← dosya adı = CARLA kare numarası
    │   └── ...
    └── labels/
        ├── 004512.json  ← aynı ada sahip görüntünün etiketi
        └── ...
```

### meta.json

Oturumun hangi ayarlarla çekildiğini söyler: `map`, `spawn`, `seed`, `weather`, `motion_blur`, `img_w`, `img_h`, `fov`, `every`, `frames`, `filters` (eşikler), `classes`, `label_version`, `date`.

### Etiket dosyası

```json
{
  "frame": 4512,
  "step": 30,
  "speed": 8.4,
  "signs": [
    {
      "id": 123,
      "key": "yol_ver@-45.2,120.7,1.8",
      "obj": "BP_Yield5_SM_1",
      "cls": 2,
      "name": "yol_ver",
      "box": [812, 301, 851, 342],
      "distance": 23.6,
      "cos": 0.91,
      "occlusion": 0.0
    }
  ]
}
```

| Alan | Anlamı |
|---|---|
| `box` | Levha plakasının 2D kutusu, piksel `[x1, y1, x2, y2]` |
| `key` | **Levhanın kalıcı kimliği** (sınıf + dünya konumu). Aynı levha her oturumda aynı key'e sahip |
| `id`, `obj` | CARLA içi kimlikler. Harita her yüklendiğinde değişebilir, **kullanmayın** |
| `distance` | Kameraya uzaklık (m) |
| `cos` | Levha kameraya ne kadar dik bakıyor (1 = tam karşıdan) |
| `occlusion` | Levhanın önü ne oranda kapalı (0 = açık) |

`signs` boş olabilir: o karede görünür levha yok demektir.

## 5. Hangi levhalar etiketli?

Sadece **gerçekten görünür** levhalar etiketlenir. Şu filtrelerden birine takılan levha etikete girmez:

| Filtre | Eşik |
|---|---|
| Arkası dönük | levha kameraya bakmıyor |
| Çok yandan | `cos < 0.3` |
| Çok küçük | kutunun kısa kenarı < 15 px |
| Engellenmiş | önü %40'tan fazla kapalı (derinlik kamerasıyla ölçüldü) |
| Çok uzak | > 60 m |

⚠️ **Önemli sonuç:** Bir görüntüde etiketsiz ama gözle görülen bir levha olabilir (örneğin çok küçük ya da yandan). "Levha değil" örneği üretirken rastgele kesit alıyorsanız bunu aklınızda tutun.

## 6. Kurallar (mutlaka okuyun)

1. **Train/test ayrımını `key`'e göre yapın, kareye göre değil.** Aynı levha birçok karede ve 6 sette görünür. Rastgele bölerseniz aynı levha hem train hem test'e düşer ve sonuçlar yapay olarak yüksek çıkar. `sklearn.model_selection.GroupShuffleSplit` ile `groups=key` kullanın.
2. **Sınıflar dengesiz.** `dur` en az örnekli sınıf. Modellerde `class_weight="balanced"` deneyin.
3. **Blur deneyi:** ClearNoon `b0` ve `b0.45` setleri aynı spawn + aynı kare numarasıyla eşleşir. Karşılaştırma yaparken bu eşleşmeyi kullanın.
4. Veri setini değiştirmeyin. Bir sorun görürseniz gruba yazın, yeni sürüm olarak üretelim.

## 7. Hızlı başlangıç: levha kesitlerini çıkarmak

```python
import json
from pathlib import Path
import cv2

RAW = Path("data/raw")

crops = []   # (görüntü, cls, key, oturum meta)
for session in RAW.iterdir():
    meta_file = session / "meta.json"
    if not meta_file.exists():
        continue
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    for label_file in (session / "labels").glob("*.json"):
        label = json.loads(label_file.read_text(encoding="utf-8"))
        if not label["signs"]:
            continue
        img = cv2.imread(str(session / "rgb" / f"{label_file.stem}.jpg"))
        for s in label["signs"]:
            x1, y1, x2, y2 = s["box"]
            crop = img[y1:y2, x1:x2]
            crops.append((crop, s["cls"], s["key"], meta["weather"], meta["motion_blur"]))

print(len(crops), "kesit")
```

Örnek büyüklük: CloudyNoon seti tek başına 4.700 görüntüden **2.053 kesit** veriyor.

## 8. İletişim

Veriyi üreten kod: `src/simulation/collect_data.py`. Komut: `.\run collect --help`.
Detaylı plan: `docs/Dataset_Plan.md`. Sorular için: Alperen.
