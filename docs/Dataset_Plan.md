# Veri Toplama Planı

Bu doküman veri setinin **nasıl** toplanacağını anlatır. **Neyi** topladığımız (sınıflar, haritalar) için: [Dataset Classes](Dataset_Classes.md).

Durum işaretleri: ✅ ekipçe kararlaştırıldı · 🔧 kodda uygulandı · 💡 öneri, karar bekliyor

---

## 1. Hareket bulanıklığı: iki ayrı set ✅ 🔧

CARLA'nın RGB kamerasında hareket bulanıklığı (motion blur) varsayılan olarak açıktır. Araç hızlandıkça, özellikle yakındaki levhalar bulanıklaşır. Bunun sistem başarısına etkisini ölçmek için:

- **Aynı rota iki kez çekilir:**
  - **Blursuz set:** `motion_blur_intensity = 0`
  - **Blurlu set:** CARLA varsayılanı (`motion_blur_intensity = 0.45`)
- **Blur ayarı her oturumun metadata'sına yazılır** (bkz. Bölüm 2).
- **Sıra:** Pipeline (tespit → özellik çıkarımı → sınıflandırma) önce **blursuz** setle geliştirilir. Sonra blurlu set eklenir ve blur'un etkisi raporda **ayrı bir bulgu** olarak gösterilir.

Kullanım (`--blur` varsayılanı 0, yani blursuz):

```powershell
.\run collect --frames 120 --spawn 169               # blursuz
.\run collect --frames 120 --spawn 169 --blur 0.45   # aynı rota, blurlu
```

### Neden güçlü bir deney?

Aynı `--seed` ve `--spawn` ile CARLA aynı sürüşü **birebir** tekrarlar. Böylece iki set kare kare aynı sahneyi içerir; aradaki **tek fark blur** olur. Bu, sonuçlara başka hiçbir değişkenin karışmadığı kontrollü bir deneydir.

### Önerilen deney tasarımı 💡

| Deney | Eğitim | Test | Cevapladığı soru |
|---|---|---|---|
| A | Blursuz | Blursuz | Temel başarı (referans) |
| B | Blursuz | Blurlu | Blur başarıyı ne kadar düşürüyor? |
| C | Blursuz + blurlu | Blurlu | Blurlu veriyle eğitmek düşüşü telafi ediyor mu? |

### Teknik notlar

- **Eşleştirme adım sırasıyla (`step`) yapılır, kare numarasıyla değil.** CARLA'nın kare sayacı her oturumda farklı bir sayıdan başlar. **Doğrulandı:** blurlu ve blursuz 20 karelik iki oturumda adımlar, levhalar ve kutular 20/20 birebir aynı çıktı.
- **Trafik eklenirse** diğer araçların da aynı davranması için Traffic Manager sabit tohumla çalıştırılır (`tm.set_random_device_seed`). **Kontrol:** iki setteki görünür levha sayıları kare kare aynı çıkmalı.
- **Hız da kaydedilir.** Blur hıza bağlıdır. Böylece "blur hangi hızdan sonra sorun oluyor?" sorusu da analiz edilebilir.

---

## 2. Oturum yapısı ve metadata 🔧

Her `.\run collect` çalıştırması ayrı bir oturum klasörü oluşturur:

```
data/raw/<harita>_<hava>_b<blur>_<tarih_saat>/     ör. Town15_ClearNoon_b0_20261204_144640
├── meta.json              oturum bilgileri
├── rgb/<kare_no>.png      kamera görüntüleri
├── labels/<kare_no>.json  her karedeki görünür levhalar (bkz. 3.6)
└── boxes/<kare_no>.png    sadece --draw ile: kontrol amaçlı renkli kutular
```

`meta.json` alanları:

| Alan | Örnek | Neden |
|---|---|---|
| `map` | `Town15` | |
| `spawn`, `seed` | `169`, `42` | Oturumu birebir tekrar üretebilmek için |
| `weather` | `ClearNoon` | Hava/ışık analizi |
| `motion_blur` | `0.0` / `0.45` | Blur deneyi |
| `traffic` | `0` | Engel analizi (trafik henüz eklenmedi) |
| `img_w`, `img_h`, `fov` | `1280`, `720`, `90` | İzdüşümün tekrarı için |
| `every`, `frames` | `10`, `120` | |
| `filters` | `max_dist`, `min_px`, `min_cos`, `max_occ` | Etiketlerin hangi eşiklerle üretildiği |
| `classes` | `{"1": "dur", ...}` | Sınıf numaralarının anlamı |
| `label_version` | `2` | Etiket formatının sürümü (aşağıda) |
| `date` | `2026-12-04T14:46:40` | |

### Etiket sürümü (`label_version`)

Etiket formatı ya da filtre mantığı değiştiğinde `collect_data.py` içindeki `LABEL_VERSION` 1 artırılır ve sebebi yanına yazılır. **Farklı sürümlerle toplanan oturumlar birlikte kullanılmadan önce kontrol edilmelidir.**

| Sürüm | Değişiklik |
|---|---|
| 1 | İlk sürüm (levha kimliği olarak `obj`) |
| 2 | Sabit levha kimliği `key` eklendi (bkz. 3.5) |

---

## 3. Açık konular 💡

### 3.1 Rotalar
- Bilinen iyi rota: Town15, **spawn 169** (kasis, 30, Yol Ver bol).
- **Eksik:** Dur ve yaya geçidi için rota. `.\run map --map Town15 --goto <no>` ile bu levhaların yakınındaki başlangıç noktaları bulunacak.
- Dur için Town07 rotası da gerekli (Town15'te sadece 7 Dur var).

### 3.2 Hava ve ışık koşulları
`--weather` seçeneğiyle ayarlanır (varsayılan `ClearNoon`) 🔧. Proje dokümanındaki deney tablosuyla uyumlu önerilen set:

| Koşul | CARLA ön ayarı |
|---|---|
| Açık, öğle | `ClearNoon` |
| Bulutlu, öğle | `CloudyNoon` |
| Islak, öğle | `WetNoon` |
| Yağmurlu, öğle | `HardRainNoon` |
| Gün batımı | `ClearSunset` |
| Gece | `ClearNight` |

Öneri: önce `ClearNoon` ile pipeline'ı uçtan uca çalıştırmak, diğer koşulları sonra eklemek.

### 3.3 Trafik
Öneri: diğer araçlar eklensin. Hem sahne gerçekçi olur hem de engel filtresi gerçek engellerle test edilir.

### 3.4 Hedef sayılar
Öneri: her sınıftan en az **300 kırpım** (eğitim + test). Bir levha ortalama 5–6 karede görünür ve etiket alır. Bu durumda her sınıf için yaklaşık 50–60 farklı levha geçişi gerekir.

### 3.5 Eğitim / test ayrımı
Kural ([Dataset Classes](Dataset_Classes.md)): tabela bazında ayrım. Bir fiziksel tabelanın bütün kareleri ya eğitimde ya testte. Öneri: levhaların yaklaşık **%20'si teste**, sınıf oranları korunarak (stratified).

**Tabela kimliği olarak `key` kullanılır** 🔧. `key`, levhanın sınıfı ve haritadaki konumudur (ör. `hiz_30@344.9,111.3,119.1`). Levhalar hareket etmediği için her oturumda aynıdır.

> ⚠️ CARLA nesne adı (`obj`) kimlik olarak **kullanılmamalı**: `BP_` ile başlayan levhaların (Dur, Yol Ver, 30) adındaki sayı her harita yüklemesinde değişir. Aynı fiziksel levha iki oturumda farklı adla görünür ve eğitim/test ayrımı bozulur.

### 3.6 Etiket formatı 🔧
Her kare için `labels/<kare_no>.json`. Gerçek bir örnek:

```json
{
 "frame": 349032,
 "step": 30,
 "speed": 5.68,
 "signs": [
  {
   "id": 5837915748164267983,
   "key": "kasis@387.3,146.5,117.8",
   "obj": "SM_Signal_BumpAhead3_SM_0",
   "cls": 5,
   "name": "kasis",
   "box": [1005.1, 221.1, 1198.0, 368.5],
   "distance": 5.28,
   "cos": 0.932,
   "occlusion": 0.0
  }
 ]
}
```

| Alan | Anlamı |
|---|---|
| `frame` | CARLA kare numarası (dosya adı) |
| `step` | Oturum içindeki adım numarası (blurlu/blursuz eşleştirme) |
| `speed` | Aracın hızı (m/s) |
| `key` | **Sabit levha kimliği**, test ayrımında kullanılır |
| `id`, `obj` | CARLA'daki kimlik ve nesne adı, sadece hata ayıklama için |
| `cls`, `name` | Sınıf numarası ve adı ([Dataset Classes](Dataset_Classes.md)) |
| `box` | `[x1, y1, x2, y2]` piksel, sol üst ve sağ alt köşe |
| `distance` | Kameraya uzaklık (m) |
| `cos` | Levhanın kameraya bakma açısının kosinüsü (1 = tam karşıdan) |
| `occlusion` | Kutunun önü kapalı olan kısmının oranı (0 = tamamen açık) |

Sadece görünür (yeşil) levhalar `signs` listesine girer: ön yüzü görünen, yeterince karşıdan bakan, en az 15 piksel boyutunda ve önü %40'tan fazla kapalı olmayan levhalar.

### 3.7 Paylaşım
- Ham veri Google Drive'da, repodaki `data/raw/` yapısıyla aynı düzende tutulur.
- Her oturum ayrı bir zip dosyası olarak yüklenir. `meta.json` dosyası oturumun içinde yer alır.
- Drive linki: *(eklenecek)*