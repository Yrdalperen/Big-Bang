# Veri Toplama Planı

Bu doküman veri setinin **nasıl** toplanacağını anlatır. **Neyi** topladığımız (sınıflar, haritalar) için: [Dataset Classes](Dataset_Classes.md).

Durum işaretleri: ✅ ekipçe kararlaştırıldı · 💡 öneri, karar bekliyor

---

## 1. Hareket bulanıklığı: iki ayrı set ✅

CARLA'nın RGB kamerasında hareket bulanıklığı (motion blur) varsayılan olarak açıktır. Araç hızlandıkça, özellikle yakındaki levhalar bulanıklaşır. Bunun sistem başarısına etkisini ölçmek için:

- **Aynı rota iki kez çekilir:**
  - **Blursuz set:** `motion_blur_intensity = 0`
  - **Blurlu set:** CARLA varsayılanı (`motion_blur_intensity = 0.45`)
- **Blur ayarı her oturumun metadata'sına yazılır** (bkz. Bölüm 2).
- **Sıra:** Pipeline (tespit → özellik çıkarımı → sınıflandırma) önce **blursuz** setle geliştirilir. Sonra blurlu set eklenir ve blur'un etkisi raporda **ayrı bir bulgu** olarak gösterilir.

### Neden güçlü bir deney?

Aynı `--seed` ve `--spawn` ile CARLA aynı sürüşü **birebir** tekrarlar. Böylece iki set kare kare aynı sahneyi içerir; aradaki **tek fark blur** olur. Bu, sonuçlara başka hiçbir değişkenin karışmadığı kontrollü bir deneydir.

### Önerilen deney tasarımı 💡

| Deney | Eğitim | Test | Cevapladığı soru |
|---|---|---|---|
| A | Blursuz | Blursuz | Temel başarı (referans) |
| B | Blursuz | Blurlu | Blur başarıyı ne kadar düşürüyor? |
| C | Blursuz + blurlu | Blurlu | Blurlu veriyle eğitmek düşüşü telafi ediyor mu? |

### Teknik notlar

- **Eşleştirme adım sırasıyla yapılır, kare numarasıyla değil.** CARLA'nın kare sayacı her oturumda farklı bir sayıdan başlar. Bu yüzden her kare için oturum içindeki adım numarası da kaydedilir.
- **Trafik eklenirse** diğer araçların da aynı davranması için Traffic Manager sabit tohumla çalıştırılır (`tm.set_random_device_seed`). **Kontrol:** iki setteki görünür levha sayıları kare kare aynı çıkmalı.
- **Hız da kaydedilir.** Blur hıza bağlıdır. Böylece "blur hangi hızdan sonra sorun oluyor?" sorusu da analiz edilebilir.

---

## 2. Oturum metadata'sı 💡

Her oturum klasörüne bir `meta.json` dosyası yazılır. Önerilen alanlar:

| Alan | Örnek | Neden |
|---|---|---|
| `map` | `Town15` | |
| `spawn`, `seed` | `169`, `42` | Oturumu birebir tekrar üretebilmek için |
| `motion_blur` | `0.0` / `0.45` | Blur deneyi |
| `weather` | `ClearNoon` | Hava/ışık analizi |
| `traffic` | `0` / `30` | Engel analizi |
| `img_w`, `img_h`, `fov` | `1280`, `720`, `90` | İzdüşümün tekrarı için |
| `every`, `frames` | `10`, `120` | |
| `filters` | `min_px`, `min_cos`, `max_occ`, `max_dist` | Etiketlerin hangi eşiklerle üretildiği |
| `git_commit` | `3f56eb5` | Verinin hangi kod sürümüyle üretildiği |
| `date` | `2026-12-02T22:16` | |

Kare bazındaki etiketler (sınıf, kutu, levha kimliği, mesafe, engel oranı, adım no, hız) ayrı bir etiket dosyasında tutulur (bkz. Bölüm 3.6).

---

## 3. Açık konular 💡

### 3.1 Rotalar
- Bilinen iyi rota: Town15, **spawn 169** (kasis, 30, Yol Ver bol).
- **Eksik:** Dur ve yaya geçidi için rota. `.\run map --map Town15 --goto <no>` ile bu levhaların yakınındaki başlangıç noktaları bulunacak.
- Dur için Town07 rotası da gerekli (Town15'te sadece 7 Dur var).

### 3.2 Hava ve ışık koşulları
Proje dokümanındaki deney tablosuyla uyumlu önerilen set:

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

### 3.6 Etiket formatı
Öneri: her kare için `labels/<kare_no>.json`:

```json
{
  "frame": 116241,
  "step": 1050,
  "speed": 8.4,
  "signs": [
    {"id": 4521, "cls": 3, "name": "hiz_30",
     "box": [1120, 307, 1213, 427],
     "distance": 14.2, "cos": 0.91, "occlusion": 0.02}
  ]
}
```

Sadece görünür (yeşil) levhalar `signs` listesine girer.

### 3.7 Paylaşım
- Ham veri Google Drive'da, repodaki `data/raw/` yapısıyla aynı düzende tutulur.
- Her oturum ayrı bir zip dosyası olarak yüklenir. `meta.json` dosyası oturumun içinde yer alır.
- Drive linki: *(eklenecek)*
