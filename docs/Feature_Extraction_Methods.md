# Trafik Levhalarında Özellik Çıkarımı (Feature Extraction)

## 1. Amaç ve Kapsam

Özellik çıkarımı (Feature Extraction), bir görüntünün sınıflandırılmasında kullanılabilecek ayırt edici bilgilerin sayısal bir özellik vektörüne dönüştürülmesi işlemidir.

Trafik levhalarının tanınmasında görüntünün tamamını doğrudan makine öğrenmesi algoritmasına vermek yerine renk, şekil, kenar, doku ve sembol gibi ayırt edici özelliklerden yararlanılabilir.

Trafik levhalarında kullanılabilecek temel özellikler şunlardır:

- Renk özellikleri
- Geometrik şekil özellikleri
- Kenar ve gradyan özellikleri
- Doku özellikleri
- Yerel anahtar noktalar
- Sembol ve karakter özellikleri

Bu dokümanın amacı, trafik levhalarında kullanılabilecek özellik çıkarım yöntemlerini incelemek, çalışma prensiplerini açıklamak ve proje kapsamında kullanılabilecek yöntemleri değerlendirmektir.

---

## 2. Renk Tabanlı Özellik Çıkarımı

Trafik levhaları belirli renk standartlarına sahip olduğundan renk bilgisi, levhaların tespit edilmesinde ve sınıflandırılmasında önemli bir özelliktir.

Örneğin:

- Kırmızı: Yasaklama ve tehlike levhaları
- Mavi: Mecburiyet ve bilgilendirme levhaları
- Sarı: Öncelik ve bazı uyarı levhaları
- Beyaz: Arka plan ve bilgilendirme alanları
- Siyah: Yazılar, rakamlar ve semboller

Projenin sınıflarında kırmızı (Dur, Yol Ver, Kasis), mavi (Yaya geçidi) ve beyaz zemin üzerinde siyah yazı (30) kullanılmaktadır. Sarı renkli bir sınıf bulunmamaktadır.

### 2.1. Renk Histogramı (Color Histogram)

Renk histogramı, görüntü içerisindeki renk değerlerinin bulunma sıklığını temsil eden bir yöntemdir.

Görüntüdeki pikseller renk aralıklarına ayrılır ve her aralıkta bulunan piksel sayısı hesaplanır. Elde edilen histogram normalize edilerek özellik vektörüne dönüştürülür.

Normalize edilmiş histogram:

$$
h_i = \frac{n_i}{N}
$$

Burada:

- $h_i$: Normalize edilmiş histogram değeri
- $n_i$: İlgili renk aralığındaki piksel sayısı
- $N$: Toplam piksel sayısı

Örnek bir trafik levhasının renk dağılımı:

| Renk | Piksel oranı |
|---|---:|
| Kırmızı | %40 |
| Beyaz | %45 |
| Siyah | %10 |
| Diğer | %5 |

Örnek özellik vektörü:

`[0.40, 0.45, 0.10, 0.05]`

Bu değerler temsili olup deneysel sonuç değildir.

#### Avantajları

- Hesaplama maliyeti düşüktür.
- Uygulanması kolaydır.
- Trafik levhalarının renk gruplarına ayrılmasını sağlar.
- Normalize edildiğinde piksel sayısındaki değişimlerin etkisi azalır.

#### Dezavantajları

- Renklerin görüntü içerisindeki konumunu doğrudan temsil etmez.
- Aydınlatma koşullarından etkilenebilir.
- Aynı renge sahip farklı levhaları tek başına ayırt edemez.

### 2.2. HSV Renk Uzayı

HSV (Hue, Saturation, Value), renk bilgisini üç farklı bileşen üzerinden temsil eden bir renk uzayıdır.

- Hue (H): Renk tonu
- Saturation (S): Renk doygunluğu
- Value (V): Parlaklık

RGB görüntünün HSV renk uzayına dönüştürülmesi, renk ve parlaklık bilgilerinin ayrı ayrı değerlendirilmesini sağlar.

HSV renk uzayı kullanılarak:

1. Görüntü HSV formatına dönüştürülür.
2. İlgili renk aralıkları belirlenir.
3. Renk maskeleri oluşturulur.
4. Renk histogramları veya renklerin piksel oranları hesaplanır.
5. Elde edilen değerler özellik vektörüne dönüştürülür.

HSV dönüşümü tek başına bir özellik çıkarım yöntemi değildir. Histogram ve renk oranı gibi özelliklerin hesaplanmasında kullanılan bir görüntü temsil biçimidir.

#### Trafik Levhalarında Kullanımı

Kırmızı, mavi ve sarı renklerin tespit edilmesinde kullanılabilir. CARLA simülasyonunda farklı hava ve aydınlatma koşullarında elde edilen görüntüler üzerinde renk tabanlı özelliklerin dayanıklılığı değerlendirilebilir.

#### Avantajları

- Renk ve parlaklık bilgilerini ayrı temsil eder.
- Renk tabanlı maskeleme işlemlerini kolaylaştırır.
- RGB renk uzayına göre bazı aydınlatma değişimlerine karşı daha kullanışlıdır.

#### Dezavantajları

- Yoğun gölge, sis ve düşük ışık koşullarından etkilenebilir.
- Renk eşiklerinin doğru belirlenmesi gerekir.
- Düşük doygunluklu bölgelerde renk tonu güvenilir olmayabilir.

### 2.3. Projedeki Uygulama (`src/feature_extraction/color.py`)

| Parametre | Değer |
|---|---|
| Giriş | Kesit → `preprocess(..., color_space="hsv", normalize=False)` ile 64 x 64 HSV (uint8: H 0–179, S ve V 0–255) |
| Histogram | Her kanal ayrı: **H 16 kutu, S 8 kutu, V 8 kutu** (`HSV_BINS`) |
| Normalizasyon | Her kanalın histogramı kendi toplamına bölünür (toplamı 1, kesit boyutundan bağımsız) |
| **Vektör uzunluğu** | **16 + 8 + 8 = 32** (`HSV_LENGTH`), `float32` |

```python
from src.feature_extraction.color import extract_hsv
vec = extract_hsv(crop)      # (32,) float32 = [H(16) | S(8) | V(8)]
```

- Kırmızı H çemberinin iki ucundadır (0'a ve 179'a yakın): ilk ve son H kutusu ikisi de kırmızı bilgisini taşır.
- Beyaz/gri piksellerde (S düşük) H anlamsızdır; 30 levhasını S ve V histogramları tanır.

**Test:** 20–250 px, BGR / BGRA / gri girişte uzunluk hep 32, NaN yok. Kesit başına ~0,03–0,06 ms. Sadece **train** levhalarında (≥ 20 px, 5.574 kesit) sınıf ortalamaları: Dur en canlı kırmızı (S ~125), Yaya tek mavi sınıf, 30'un doygunluğu çok düşük (S ~19). Yol Ver ile Kasis renkte birbirine çok benzer; onları HOG (iç sembol) ve şekil (üçgen yönü) ayırır.

**Deney (RF, ClearNoon b0, train+val gruplu CV):** Sadece renkle doğruluk, önceki geçici H-histogramına (32 kutu, sadece H) göre **0,889 → 0,934**. HOG + HSV birlikte 0,992 (HOG baskın).

#### Hava ve blur dayanıklılığı

**Soru:** Gün batımında ve yağmurda renk histogramı kayıyor mu, bu doğruluğu bozuyor mu?

**Yöntem:** Her ClearNoon (blur 0) kesiti, aynı levhanın diğer koşulda **aynı konumdan** çekilmiş kesitiyle eşleştirildi: 153 levha, koşul başına ~1.165 çift, yalnızca train + val, kısa kenar ≥ 20 px. Kayma = histogramın yer değiştiren payı (toplam mutlak farkın yarısı).

| ClearNoon'a göre | H kayması | S kayması | V kayması | HOG benzerliği (kosinüs) |
|---|---|---|---|---|
| ClearNoon, blur 0,45 | %4 | %3 | %3 | 0,968 |
| WetNoon | %4 | %5 | %3 | 0,989 |
| CloudyNoon | %15 | %11 | %28 | 0,979 |
| ClearSunset | %25 | %18 | %31 | 0,964 |
| **HardRainNoon** | %39 | %25 | %44 | 0,928 |
| *Aynı hava, komşu kare (doğal oynama)* | %9 | %9 | %11 | 0,906 |

Son satır karşılaştırma içindir: hava değişmeden, aynı levhanın komşu karesinde (ortalama 2 m fark) görülen oynama.

Doğruluk (RF, 5 levha sınıfı, sınıf 0 yok, levha-gruplu 5 kat; eğitimdeki levhalar ölçümde yok):

| Eğitim | Özellik | ClearNoon | Blur 0,45 | WetNoon | CloudyNoon | ClearSunset | HardRainNoon |
|---|---|---|---|---|---|---|---|
| Sadece ClearNoon | Renk | 0,945 | 0,941 | 0,938 | 0,924 | 0,909 | 0,804 |
| Sadece ClearNoon | Şekil | 0,959 | 0,958 | 0,960 | 0,968 | 0,962 | 0,967 |
| Sadece ClearNoon | HOG | 0,994 | 0,992 | 0,996 | 0,995 | 0,997 | 0,988 |
| Altı koşul | Renk | 0,937 | 0,941 | 0,938 | 0,947 | 0,929 | 0,964 |
| Altı koşul | Şekil | 0,972 | 0,966 | 0,971 | 0,974 | 0,971 | 0,973 |
| Altı koşul | HOG | 0,995 | 0,996 | 0,995 | 0,997 | 0,996 | 0,993 |

**Yorum:**
- **Renk en çok şiddetli yağmurda kayıyor**, ardından gün batımı ve bulutlu hava geliyor. Blur ve ıslak zemindeki kayma doğal oynamanın altında.
- **Yağmurda renkler soluyor:** doygunluk düşüyor, en parlak V kutuları boşalıyor, beyaz/gri alanların tonu maviye dönüyor. Kırmızıda H kaymasının bir kısmı, aynı kırmızının H çemberinin bir ucundan (0) diğerine (179) geçmesidir.
- **Sadece ClearNoon ile eğitilen renk modeli yağmurda bozuluyor** (0,945 → 0,804); en çok Kasis (0,61) ve Yol Ver (0,68) etkileniyor. HOG ve şekil neredeyse değişmiyor.
- **Altı koşulla eğitmek bunu düzeltiyor** (yağmurda 0,964). Bu durumda renk için en zayıf koşul ClearSunset; Ceren'in sınıf 0 dahil ölçümünde de öyle (`docs/Classification_Experiments.md`, Bölüm 6).

**Karar:** Renk özelliği değişmeden kalsın; renk kullanan modeller tüm koşullarla eğitilsin. **Sınır:** Sınıf 0 bu ölçümde yok, bu yüzden sonuç yalnızca renk kullanan kapı (ön eleme) için doğrudan geçerli değildir.

**Görseller** (Drive'a, git'e değil): `experiments/results/hog/` altında `hava_ornekler.png`, `hava_kayma.png`, `hava_dogruluk.png`, `hava_histogram.png` (sınıf başına renk histogramları).

---

## 3. Geometrik Özellik Çıkarımı

Trafik levhalarının standart geometrik şekillere sahip olması, şekil tabanlı özellik çıkarımını önemli hale getirmektedir.

Temel trafik levhası şekilleri:

- Daire
- Üçgen
- Kare
- Dikdörtgen
- Sekizgen
- Eşkenar dörtgen

Geometrik özellikler, levhaların genel şekillerine göre birbirinden ayrılmasını sağlar.

### 3.1. Kontur Analizi (Contour Analysis)

Kontur analizi, görüntü içerisindeki nesnelerin sınırlarının belirlenmesi ve bu sınırlar üzerinden geometrik özelliklerin hesaplanması işlemidir.

Kontur analizi ile çıkarılabilecek özellikler:

- Alan (Area)
- Çevre uzunluğu (Perimeter)
- Köşe sayısı
- En-boy oranı (Aspect Ratio)
- Dairesellik (Circularity)
- Doluluk oranı (Extent)
- Dışbükey alan oranı (Solidity)

#### Alan

Konturun çevrelediği bölgenin büyüklüğünü ifade eder.

#### Çevre Uzunluğu

Konturun toplam sınır uzunluğunu ifade eder.

#### En-Boy Oranı

Nesnenin genişliğinin yüksekliğine oranıdır.

$$
AR = \frac{w}{h}
$$

Burada:

- $w$: Nesnenin genişliği
- $h$: Nesnenin yüksekliği

#### Dairesellik

Bir nesnenin daire şekline ne kadar yakın olduğunu ifade eder.

$$
C = \frac{4\pi A}{P^2}
$$

Burada:

- $C$: Dairesellik değeri
- $A$: Kontur alanı
- $P$: Kontur çevre uzunluğu

İdeal bir dairenin dairesellik değeri 1'dir.

#### Doluluk Oranı (Extent)

Kontur alanının nesneyi çevreleyen sınırlayıcı dikdörtgenin alanına oranıdır.

$$
E = \frac{A}{w \times h}
$$

#### Solidity

Kontur alanının dışbükey zarf (Convex Hull) alanına oranıdır.

$$
S = \frac{A}{A_{hull}}
$$

#### Köşe Sayısı

Kontur, çokgen yaklaşımı kullanılarak sadeleştirilebilir. Elde edilen köşe sayısı levhanın geometrik şeklinin belirlenmesinde kullanılabilir.

| Levha şekli | İdeal köşe sayısı |
|---|---:|
| Üçgen | 3 |
| Kare | 4 |
| Dikdörtgen | 4 |
| Sekizgen | 8 |

Görüntü çözünürlüğü, perspektif ve kontur yaklaşım parametreleri nedeniyle gerçek görüntülerde farklı sonuçlar elde edilebilir.

#### Avantajları

- Hesaplama maliyeti düşüktür.
- Standart geometrik şekillerin ayırt edilmesini sağlar.
- Sayısal özellik vektörü oluşturmak için uygundur.

#### Dezavantajları

- Perspektif değişimlerinden etkilenebilir.
- Eksik veya hatalı konturlar yanlış özellikler üretebilir.
- Aynı geometrik şekle sahip levhaları tek başına ayırt edemez.

### 3.2. Hu Moments (Hu Momentleri)

Hu Moments, nesnelerin geometrik şekillerini temsil etmek amacıyla kullanılan yedi adet moment tabanlı özelliktir.

Normalize edilmiş merkezi momentler kullanılarak hesaplanır.

Hu momentleri ideal koşullarda:

- Öteleme
- Ölçekleme
- Döndürme

değişimlerine karşı değişmezlik sağlar.

Yedi boyutlu özellik vektörü:

`[Hu1, Hu2, Hu3, Hu4, Hu5, Hu6, Hu7]`

Trafik levhalarının farklı boyutlarda ve yönlerde görüntülenmesi durumunda geometrik şekillerinin temsil edilmesinde kullanılabilir.

#### Avantajları

- Düşük boyutlu özellik vektörü oluşturur.
- Geometrik şekil bilgisini temsil eder.
- Ölçekleme ve döndürme değişimlerine karşı dayanıklıdır.

#### Dezavantajları

- Gürültüden ve hatalı segmentasyondan etkilenebilir.
- Perspektif değişimlerine karşı tamamen değişmez değildir.
- Levhanın iç sembollerini ayırt etmekte yetersiz kalabilir.

### 3.3. Hough Transform (Hough Dönüşümü)

Hough dönüşümü, görüntü içerisindeki belirli geometrik yapıların tespit edilmesinde kullanılan bir yöntemdir.

Başlıca türleri:

- Hough Line Transform: Doğruların tespit edilmesi
- Hough Circle Transform: Dairelerin tespit edilmesi

Hough Circle Transform özellikle dairesel trafik levhalarının belirlenmesinde kullanılabilir.

> **Proje notu:** Projenin sınıflarında dairesel levha bulunmadığından (sekizgen, ters üçgen, dikdörtgen, kare, üçgen) Hough Circle Transform öncelikli değildir. Hough Line Transform, üçgen ve dikdörtgen levhaların kenarlarını doğrulamak için yardımcı olarak kullanılabilir.

Daire denklemi:

$$
(x-a)^2+(y-b)^2=r^2
$$

Burada:

- $(a,b)$: Dairenin merkez koordinatları
- $r$: Dairenin yarıçapı

Tespit edilen geometrik yapıların yarıçap, merkez ve doğrultu gibi bilgileri özellik olarak kullanılabilir.

#### Avantajları

- Belirli geometrik şekillerin tespitinde etkilidir.
- Kısmen eksik kenarlarda da sonuç verebilir.

#### Dezavantajları

- Parametre seçimine duyarlıdır.
- Perspektif nedeniyle elips biçiminde görünen dairesel levhalarda performansı düşebilir.
- Hesaplama maliyeti parametre uzayına bağlı olarak artabilir.

### 3.4. Projedeki Uygulama (`src/feature_extraction/shape.py`)

| Adım | Değer |
|---|---|
| Giriş | Kesit → `preprocess` ile 64 x 64 BGR (uint8) |
| Levha maskesi | Kaan'ın renk eşikleri (`experiments/configs/image_processing.json` v1): kırmızı H 0–9 / 170–179, mavi H 100–135, S ≥ 40, V ≥ 80. Maske %2'den azsa (beyaz/gri 30 levhası) gri görüntüde **Otsu**; kenara daha az değen taraf levha sayılır |
| Temizleme | 3 x 3 kapanış (morphological close) |
| Dış hat | Alanı ≥ %2 olan **tüm** dış konturların **dışbükey örtüsü** (convex hull) |
| **Vektör uzunluğu** | **7** (`SHAPE_LENGTH`), `float32` |

| # | Özellik | Tanım |
|---|---|---|
| 1 | `aspect` | genişlik / yükseklik (sınırlayıcı kutu) |
| 2 | `extent` | dış hat alanı / kutu alanı |
| 3 | `solidity` | renkli (maske) alan / dış hat alanı: dış hattın ne kadarı boyalı |
| 4 | `circularity` | 4πA / P² (en fazla 1) |
| 5 | `corners` | `approxPolyDP` (ε = 0,04 · çevre) köşe sayısı, en fazla 10 |
| 6 | `tri_dir` | ağırlık merkezinin dikey konumu, kutuya göre (0 üst, 1 alt) |
| 7 | `found` | dış hat bulundu mu (1/0). Bulunamazsa 7 değerin hepsi 0 |

```python
from src.feature_extraction.shape import extract_shape
vec = extract_shape(crop)      # (7,) float32
```

**Neden tek kontur yerine dışbükey örtü?** İlk denemede en büyük kontur alındı. Yaya levhasında beyaz üçgen mavi kareyi parçalara ayırdığı için en büyük parça sadece bir köşe çıktı (`aspect` ~0,63, 3 köşe). 30 levhasında Otsu konturu tırtıklıydı. Tüm büyük parçaları saran örtü ikisini de düzeltti: Yaya'da 828 kesitin 817'si 4 köşe, 30'da 1.248'in 1.173'ü 4 köşe. Bu yüzden `solidity`, "kontur / örtü" yerine "renkli alan / örtü" olarak tanımlandı.

**Test:** 20–250 px, BGR / BGRA / gri, tamamen siyah / beyaz girişte uzunluk hep 7, NaN yok. Kesit başına ~0,09 ms (hızlandırma sonrası ~0,065 ms, aşağıya bkz.). Sadece **train** levhalarında (≥ 20 px, 5.574 kesit) sınıf ortalamaları:

| Sınıf | aspect | extent | solidity | circularity | corners | tri_dir |
|---|---|---|---|---|---|---|
| dur | 0,99 | 0,81 | 0,98 | 0,95 | 7,2 | 0,49 |
| yol_ver | 1,03 | 0,62 | 0,76 | 0,74 | 3,5 | **0,37** |
| kasis | 0,99 | 0,67 | 0,60 | 0,76 | 3,7 | **0,60** |
| yaya_gecidi | 1,00 | 0,92 | 0,51 | 0,83 | 4,0 | 0,49 |
| hiz_30 | 0,99 | 0,90 | 0,72 | 0,83 | 4,0 | 0,48 |

- **`tri_dir` Yol Ver ile Kasis'i neredeyse kusursuz ayırır:** Yol Ver'in %99,6'sı 0,5'in altında, Kasis'in %99,9'u üstünde. Renkte birbirine en çok karışan iki sınıfın ayrımı bu özellikle yapılır.
- **`corners` üçgenlerde güvenilir değil** (Kaan'ın gözlemiyle aynı): kesit kutusu sivri uçları kestiği için üçgenlerin ~%40'ı 4 köşe çıkar. Sekizgen (Dur) ile 4 köşeliler arasında ise iyi ayırır.
- 30 levhasının %98'i Otsu ile bulunur; 13 kesitte (%1) dış hat bulunamadı (`found` = 0).

**Hızlandırma (çıktı birebir aynı):** 0,088 → ~0,065 ms/kesit.
- Renk maskesi: üç ayrı `inRange` + birleştirme yerine **ton tablosu** (`cv2.LUT`, 256 elemanlı: "bu ton kırmızı/mavi mi?") + tek S/V eşiği. 18,5 → 8,6 µs.
- Renkli alan: hiçbir parça elenmediyse (çoğu kesit) seçilenleri çizip kesiştirmek yerine maskedeki pikseller doğrudan sayılır.
- `np.nan_to_num` (her çağrıda ~5 µs) sadece gerçekten NaN/sonsuz varsa çalışır.
- Test: `.venv\Scripts\python.exe -m test.test_shape` (değişen parçalar eski yöntemlerle 200 kesitte aynı; uzunluk/NaN; yapay şekillerde köşe sayısı ve üçgen yönü).
- Kalan ~65 µs çoğunlukla zorunlu OpenCV çağrılarıdır (boyutlandırma + HSV ~17 µs, kapanış + kontur ~13 µs). 0,05 hedefi için `hsv` grubuyla aynı 64 x 64 HSV görüntüsü paylaşılabilir; kaskad kapısı adayların %95'ini elediği için (kare başına ~2 ms) şimdilik gerekli görülmedi.

---

## 4. HOG (Histogram of Oriented Gradients)

HOG, görüntü içerisindeki gradyan yönlerinin ve büyüklüklerinin dağılımını analiz eden bir özellik çıkarım yöntemidir.

Nesnelerin kenarlarını, dış sınırlarını ve iç yapılarını temsil etmek amacıyla kullanılır.

Trafik levhalarında özellikle aynı renk ve geometrik şekle sahip ancak farklı semboller içeren levhaların ayırt edilmesinde kullanılabilir.

Projede bunun en önemli örneği **30** levhasıdır. CARLA'daki 30 levhası beyaz zemin üzerinde siyah "SPEED LIMIT 30" yazısı bulunan dikey bir dikdörtgendir (bkz. [Dataset_Classes.md](Dataset_Classes.md)). Haritalarda bu levhaya renk ve dış şekil olarak benzeyen başka beyaz dikdörtgen tabelalar da bulunur ve bunlar **0 - Levha değil** sınıfına girer.

Renk histogramı ve geometrik özellikler bu tabelaları birbirinden ayıramaz. Ancak levhanın içindeki yazı ve rakamların oluşturduğu gradyan dağılımı farklıdır. HOG bu farkı yakalayarak 30 levhasının diğer beyaz tabelalardan ayrılmasını sağlar.

### 4.1. Çalışma Prensibi

HOG algoritmasının temel aşamaları:

1. Görüntünün sabit bir boyuta getirilmesi
2. Görüntünün gri seviyeye dönüştürülmesi
3. Yatay ve dikey gradyanların hesaplanması
4. Gradyan büyüklüğü ve yönünün hesaplanması
5. Görüntünün küçük hücrelere ayrılması
6. Her hücre için yön histogramının oluşturulması
7. Hücrelerin bloklar halinde normalize edilmesi
8. Histogramların birleştirilerek özellik vektörünün oluşturulması

### 4.2. Gradyan Hesaplama

Yatay gradyan:

$$
G_x = I(x+1,y)-I(x-1,y)
$$

Dikey gradyan:

$$
G_y = I(x,y+1)-I(x,y-1)
$$

Gradyan büyüklüğü:

$$
G = \sqrt{G_x^2+G_y^2}
$$

Gradyan yönü:

$$
\theta = \operatorname{atan2}(G_y,G_x)
$$

Burada:

- $I$: Piksel yoğunluk değeri
- $G_x$: Yatay gradyan
- $G_y$: Dikey gradyan
- $G$: Gradyan büyüklüğü
- $\theta$: Gradyan yönü

### 4.3. Hücre ve Blok Yapısı

HOG algoritmasında görüntü küçük hücrelere ayrılır. Her hücre içerisinde gradyan yönlerine göre histogram oluşturulur.

Yaygın kullanılan örnek parametreler:

| Parametre | Değer |
|---|---|
| Görüntü boyutu | 64 x 64 |
| Hücre boyutu | 8 x 8 |
| Blok boyutu | 2 x 2 hücre |
| Yön aralığı | 0-180 derece |
| Histogram kutusu | 9 |
| Blok adımı | 1 hücre |

Bu parametrelerle:

- Hücre sayısı: 8 x 8
- Blok sayısı: 7 x 7
- Her bloktaki özellik sayısı: 2 x 2 x 9 = 36
- Toplam özellik sayısı: 7 x 7 x 36 = 1764

Dolayısıyla 64 x 64 boyutundaki bir görüntü, 1764 boyutlu bir HOG özellik vektörü ile temsil edilebilir.

Bu parametreler örnek niteliğindedir ve deneysel çalışmalar sonucunda değiştirilebilir.

### 4.4. Avantajları

- Kenar ve şekil bilgilerini başarılı şekilde temsil eder.
- Trafik levhalarındaki sembollerin ayırt edilmesini sağlar.
- Blok normalizasyonu sayesinde bazı aydınlatma değişimlerine karşı dayanıklıdır.
- SVM, KNN ve Random Forest gibi sınıflandırıcılarla kullanılabilir.

### 4.5. Dezavantajları

- Büyük perspektif ve dönme değişimlerinden etkilenebilir.
- Düşük çözünürlüklü görüntülerde detay kaybı yaşanabilir.
- Parametrelere bağlı olarak yüksek boyutlu özellik vektörleri oluşturabilir.
- Gri seviyeli kullanımda renk bilgisini doğrudan temsil etmez.

### 4.6. Projedeki Uygulama (`src/feature_extraction/hog.py`)

Kullanılan parametreler (kodda `HOG_PARAMS`):

| Parametre | Değer |
|---|---|
| Giriş | Kesit → `preprocess(..., color_space="gray")` ile 64 x 64 gri |
| Gradyan | `[-1, 0, 1]` filtresi (yatay ve dikey), kenarda komşu piksel tekrarı |
| Hücre boyutu | 8 x 8 piksel → 8 x 8 = 64 hücre |
| Blok boyutu | 2 x 2 hücre (16 x 16 piksel) |
| Blok adımı | 1 hücre (8 piksel) → 7 x 7 = 49 blok |
| Yön sayısı | 9 kutu, 0–180 derece (işaretsiz gradyan, kutu genişliği 20°) |
| Oylama | Her pikselin büyüklüğü en yakın iki yön kutusuna doğrusal paylaştırılır |
| Blok normalizasyonu | L2-Hys: L2 → 0.2'de kırpma → tekrar L2 |
| **Vektör uzunluğu** | **7 x 7 x (2 x 2 x 9) = 1764**, `float32` |

```python
from src.feature_extraction.hog import extract_hog, extract_hog_batch
vec = extract_hog(crop)                  # (1764,) float32, herhangi boyutta BGR/BGRA/gri kesit
X = extract_hog_batch([crop1, crop2])    # (2, 1764) -> sınıflandırıcıya X olarak
```

Görselleştirme: `python -m src.feature_extraction.hog levha.png` → `experiments/results/hog/` altına *giriş | 64x64 gri | HOG* görseli yazar.

**Not:** OpenCV 5'te `cv2.HOGDescriptor` ana paketten çıkarıldı (`requirements.txt`'te `opencv-python` sürümü sabit değil) ve scikit-image kurulu değil. Bu yüzden HOG, ek paket gerektirmeden NumPy ile yazıldı.

**Test (433 test kesiti, 5 sınıf):** Hepsi 1764 uzunlukta vektör verdi, NaN yok, değerler 0–0.78 arası, her blok normu ≤ 1. Kesit başına ~0.7 ms (hızlandırma sonrası ~0,18 ms, aşağıya bkz.). Yapay görüntülerle yön kontrolü yapıldı (dikey kenar → 0°/180° kutuları, yatay kenar → 90° kutusu).

**Örnek görselleştirme:** `experiments/results/hog/hog_ornekler.png` (her sınıftan bir kesit). Dur'da sekizgen kenarı ve harf dikeyleri, 30'da rakam kıvrımları, üçgenlerde kenar yönleri (Yol Ver ters, Kasis ve Yaya düz) açıkça görülüyor.

**Gözlem:** Gri dönüşümde kırmızı zemin ile beyaz yazı arasındaki fark azalıyor (Yol Ver'deki "YIELD" yazısı zayıf çıkıyor). Renk bilgisi HSV histogramından gelecek.

#### Hızlandırma (çıktı değişmeden)

Hat kare başına ≤ 50 ms hedefliyor; HOG aday başına 0,73 ms ile özellik aşamasının darboğazıydı. Aynı vektörü veren, daha hızlı bir hesap yazıldı:

| Değişiklik | Eski | Yeni |
|---|---|---|
| Hücre histogramı | `np.add.at` (her oy tek tek) | `np.bincount` (tüm oylar tek geçişte) |
| Bloklar (7 x 7) | 49 turluk Python döngüsü | 4 kaydırılmış dilim yan yana → `(N, 7, 7, 36)`, tek seferde L2-Hys |
| Gradyan | `cv2.filter2D` (kesit kesit) | NumPy dilimleme, tüm kesitler için birden (aynı [-1, 0, 1], kenarda tekrar) |
| Toplu çağrı | `extract_hog_batch` içeride döngü | `(N, 64, 64)` dizi; gradyan, histogram, bloklar hepsi birden |

**Doğruluk testi** (`.venv\Scripts\python.exe -m test.test_hog`): Eski kodun dondurulmuş kopyasıyla 100 rastgele (20–250 px, BGR / BGRA / gri, düz siyah / beyaz) ve 100 gerçek kesitte karşılaştırıldı. En büyük fark **1,5e-07** (sınır 1e-5). Eğitilmiş modeller etkilenmez.

**Hız** (`.venv\Scripts\python.exe -m src.feature_extraction.features --limit 1000`, ms/kesit):

| Özellik | Boyut | Tekli | Toplu (30'luk) | Toplu (1000) |
|---|---|---|---|---|
| hog (önce: 0,73) | 1764 | **0,18** | 0,22 | 0,24 |
| hsv | 32 | 0,03 | 0,03 | 0,03 |
| shape (önce 0,09) | 7 | 0,07 | 0,07 | 0,07 |
| hog + hsv + shape | 1803 | 0,30 | 0,32 | 0,33 |

- HOG **~4 kat** hızlandı; hedef (aday başına ≤ 0,3 ms) karşılandı. 30 adaylı bir karede HOG ~6 ms, üç grup birlikte ~10 ms.
- **Toplu çağrının ek kazancı yok** (hatta biraz yavaş): Python yükü artık küçük; kalan süre piksel başına hesaptan geliyor ve büyük ara diziler işlemci önbelleğine sığmadığı için grup büyüdükçe biraz yavaşlıyor. Tek bincount ve kesit kesit histogram denendi, %5–15'ten fazla kazandırmadı. Hat için tekli ya da toplu çağrı fark etmez; `extract_features_batch` tek satırda tüm adayları verir.

#### Küçük kesitlerde HOG (20 / 30 px)

Kaan'ın sorusu: sınıflandırıcı 20–30 px'lik adaylarda ne kadar güvenilir? Özellik tarafından katkı: küçük bir kesit 64 x 64'e **büyütüldüğünde** HOG neye benziyor ve büyütme yöntemi fark ediyor mu?

**Yöntem:** Sadece **train** levhalarından kısa kenarı 60–120 px olan 1.020 kesit (her sınıftan ≤ 300) 60 x 60'a getirildi; uzaktan görünüşü taklit etmek için 30, 20 ve 15 px'e küçültüldü (INTER_AREA), sonra farklı yöntemlerle 64 x 64'e büyütülüp HOG'u çıkarıldı. Böylece aynı levhanın tek farkı boyut olur. İki ölçü:
- **60 px ile benzerlik:** küçük hâlin HOG'u ile 60 px hâlinin HOG'u arasındaki kosinüs benzerliği (1 = aynı).
- **Merkez doğruluğu:** sınıf merkezleri 60 px HOG'larından; küçük hâller en yakın merkeze atanır (bilgi kaybının kaba ölçüsü, sınıflandırıcı değil).

| Boyut | Büyütme | 60 px ile benzerlik | Merkez doğruluğu |
|---|---|---|---|
| 60 | LINEAR (şu anki) | 1,000 | 1,000 |
| 30 | **LINEAR (şu anki)** | 0,966 | 1,000 |
| 30 | CUBIC | 0,975 | 1,000 |
| 30 | AREA | 0,938 | 0,997 |
| 20 | **LINEAR (şu anki)** | 0,910 | 0,995 |
| 20 | CUBIC | **0,927** | 1,000 |
| 20 | AREA | 0,837 | 0,966 |
| 20 | NEAREST | 0,793 | 0,967 |
| 15 | LINEAR (şu anki) | 0,859 | 0,992 |
| 15 | CUBIC | 0,881 | 0,996 |

**Görseller** (Drive'a, git'e değil): `experiments/results/hog/kucuk_kesit_boyut.png` (5 sınıf × 60 / 30 / 20 px, kesit ve HOG yan yana), `kucuk_kesit_yontem.png` (20 px'te LINEAR / CUBIC / AREA).

**Gözlemler:**
- **Dış hat 20 px'te de korunuyor:** sekizgen, ters / düz üçgen ve kare çerçevenin HOG çizgileri 60 px'tekiyle neredeyse aynı. **İnce ayrıntı kayboluyor:** "YIELD" ve "SPEED LIMIT" yazıları ile yaya figürü 20 px'te seçilmiyor; 30 rakamı hâlâ okunuyor.
- **AREA ve NEAREST büyütmede kötü:** pikselleri kare kare tekrar ettiği için çapraz kenarları merdivene çeviriyor; HOG'da sahte yatay/dikey çizgiler çıkıyor (benzerlik 0,84 / 0,79).
- **CUBIC, LINEAR'dan biraz daha iyi** (20 px'te 0,910 → 0,927); fark küçük.
- **Sınır:** Bu deney ideal küçültme. Gerçek küçük adaylarda bulanıklık, gürültü, JPEG ve kutu kayması da var; gerçek kutulardaki sonuç aşağıda.

**Sınıflandırıcıdaki karşılığı:** Ceren'in gerçek kutulardaki ölçümü (`docs/Classification_Experiments.md`, Bölüm 3 ve 4.1; train+val, levha-gruplu 5 kat, HOG + HSV):

| Boyut | RF, sınıf 0 yok | RF, sınıf 0 var | SVM, sınıf 0 var | KNN, sınıf 0 var |
|---|---|---|---|---|
| 20–25 px | 0,994 | 0,963 | 0,978 | 0,987 |
| 25–30 px | 0,999 | 0,983 | 0,993 | 0,990 |
| 30–40 px | 0,995 | 0,986 | 0,992 | 0,992 |
| 40+ px | 0,997 | 0,980 | 0,986 | 0,989 |

"Sınıf 0 yok" sütunu ≥ 10 px ile, diğerleri ≥ 20 px ile eğitildi; sütunlar arası farkın tamamı sınıf 0'dan gelmeyebilir.

**Yorum:**
- **Küçük levhalar birbirine çok az karışıyor.** Sınıf 0 yokken 20–25 px'te doğruluk 0,994, büyük kutulardan yalnızca 0,3 puan düşük. Görsellerle uyumlu: yazılar kaybolsa da sınıfları ayıran dış hat kalıyor.
- **Zorluk "levha mı, değil mi" ayrımında.** Sınıf 0 eklenince en zayıf grup 20–25 px oluyor (RF 0,963). RF'nin HOG + HSV ile levhalar arası karışması 0; levhalardaki hataları "levha değil" diye kaçırma. Olası neden: iç ayrıntı silinince kalan basit dış hat, arka plandaki kenarlara daha çok benziyor. Bu bir yorumdur, ayrıca ölçülmedi.
- **25 px ve üstünde boyut belirleyici değil:** 25–30 px, 40+ px kadar iyi.

**Karar:**
- 20 px eşiği kalsın. 15–20 px sınıf 0 yokken iyi (0,992), ama asıl zorluğun çıktığı sınıf 0'lı durumda ölçülmedi.
- Büyütme yöntemi **LINEAR kalsın.** CUBIC'in HOG benzerliğindeki kazancı küçük (20 px'te +0,017) ve doğruluğa etkisi ölçülmedi; değiştirmek modellerin yeniden eğitilmesini gerektirir. 20–25 px'te kaçırma sorun olursa denenecek ilk şey, CUBIC'i ayrı isimle (`"hog_cubic"`) ekleyip sınıf 0 dahil bu aralıkta karşılaştırmak.

#### Parametre seçimi: hücre 8 mi 4 mü, ölçek 64 mü 32 mi?

**Yöntem:** HOG + HSV, tüm koşullar, yalnızca train + val, kısa kenar ≥ 20 px: 6.990 levha + 7.983 "levha değil" kesiti (`make_negatives --per-group 3`). Levha / rota gruplu 5 kat, bütün ayarlarda aynı katlar. Blok hep 2 x 2 hücre, adım 1 hücre, 9 yön. Fark, 64 / 8'e göredir; aralık, levha ve rota grupları yeniden örneklenerek bulundu (bootstrap). Süreler tek bilgisayarda ölçüldü.

SVM (`C=4`, `gamma = 0,25 / özellik sayısı`):

| Ölçek / hücre | HOG boyu | Doğruluk | Fark, puan [%95 aralık] | Kaçırılan | Yanlış alarm | 20–25 px levha | HardRain | HOG / aday | Tahmin / 10 aday |
|---|---|---|---|---|---|---|---|---|---|
| **64 / 8 (şu anki)** | 1764 | 0,988 | – | 182 | 3 | 0,945 | 0,987 | 0,22 ms | 10,4 ms |
| 64 / 4 | 8100 | 0,986 | −0,20 [−0,38; −0,04] | 212 | 3 | 0,937 | 0,984 | 0,25 ms | 91,5 ms |
| 32 / 4 | 1764 | 0,987 | −0,02 [−0,10; +0,06] | 185 | 3 | 0,945 | 0,986 | 0,11 ms | 11,2 ms |
| 32 / 8 | 324 | 0,988 | +0,05 [−0,24; +0,40] | 156 | 18 | 0,949 | 0,987 | 0,11 ms | 1,5 ms |

RF (100 ağaç):

| Ölçek / hücre | HOG boyu | Doğruluk | Fark, puan [%95 aralık] | Kaçırılan | Yanlış alarm | 20–25 px levha | HardRain | HOG / aday | Tahmin / 10 aday |
|---|---|---|---|---|---|---|---|---|---|
| **64 / 8 (şu anki)** | 1764 | 0,977 | – | 337 | 4 | 0,904 | 0,969 | 0,22 ms | 3,6 ms |
| 64 / 4 | 8100 | 0,975 | −0,18 [−0,47; +0,09] | 363 | 5 | 0,907 | 0,965 | 0,25 ms | 3,9 ms |
| 32 / 4 | 1764 | 0,975 | −0,21 [−0,48; +0,02] | 369 | 3 | 0,899 | 0,966 | 0,11 ms | 3,6 ms |
| 32 / 8 | 324 | 0,978 | +0,05 [−0,26; +0,41] | 323 | 10 | 0,909 | 0,972 | 0,11 ms | 3,4 ms |

**Yorum:**
- **Hücre 4 kazandırmıyor.** 64 / 4, SVM'de az ama gürültü aralığının dışında daha kötü ve tahmini yaklaşık 9 kat yavaş. Küçük kesitlerde de iyileşme yok: 20–25 px SVM'de düşüyor, RF'de fark çok küçük.
- **32 / 8 aynı doğrulukta, SVM'de yaklaşık 7 kat hızlı.** Daha az levha kaçırıyor, ama yanlış alarmı daha fazla (SVM 3 → 18, RF 4 → 10; 7.983 negatifte).
- **32 / 4 bir üstünlük sağlamıyor:** vektör boyu 64 / 8 ile aynı, yalnızca HOG hesabı daha hızlı.
- **20–25 px bütün ayarlarda en zayıf grup**; HOG parametresi bunu çözmüyor.

**Karar:** `"hog"` **64 / 8 olarak kalsın.** Hat için hız gerekirse 32 / 8 ayrı isimle (`"hog32"`) eklenip uçtan uca ölçülebilir: gerçek hatta "levha değil" adayı çok daha fazla olduğu için yanlış alarm farkı orada daha önemlidir. `"hog"` yerine konmaz, eğitilmiş modeller bozulur.

---

## 5. LBP (Local Binary Pattern)

LBP, görüntünün yerel doku özelliklerini temsil eden bir özellik çıkarım yöntemidir.

Merkez pikselin çevresindeki komşu piksellerle karşılaştırılması prensibine dayanır.

### 5.1. Çalışma Prensibi

1. Görüntü gri seviyeye dönüştürülür.
2. Bir merkez piksel belirlenir.
3. Komşu pikseller merkez piksel ile karşılaştırılır.
4. Büyük veya eşit olan komşulara 1 atanır.
5. Küçük olan komşulara 0 atanır.
6. Elde edilen ikili değer onluk sayıya dönüştürülür.
7. LBP değerlerinin histogramı oluşturulur.

LBP formülü:

$$
LBP_{P,R}=\sum_{p=0}^{P-1}s(g_p-g_c)2^p
$$

$$
s(x)=
\begin{cases}
1, & x \geq 0 \\
0, & x < 0
\end{cases}
$$

Burada:

- $P$: Komşu piksel sayısı
- $R$: Komşuluk yarıçapı
- $g_c$: Merkez piksel değeri
- $g_p$: Komşu piksel değeri

Trafik levhalarındaki yerel desenlerin, sembollerin ve karakterlerin temsil edilmesinde kullanılabilir.

### 5.2. Avantajları

- Hesaplama maliyeti düşüktür.
- Yerel doku bilgilerini temsil eder.
- Monoton gri seviye değişimlerine karşı dayanıklıdır.
- Uygulanması kolaydır.

### 5.3. Dezavantajları

- Gürültüye duyarlı olabilir.
- Genel geometrik şekli tek başına yeterli düzeyde temsil edemez.
- Düşük çözünürlüklü görüntülerde ayırt edici özellikler azalabilir.

---

## 6. SIFT (Scale Invariant Feature Transform)

SIFT, görüntü içerisindeki ayırt edici anahtar noktaları tespit eden ve bu noktaların çevresindeki özellikleri tanımlayan bir algoritmadır.

### 6.1. Çalışma Prensibi

1. Görüntünün farklı ölçeklerde temsil edilmesi
2. Difference of Gaussians (DoG) ile anahtar noktaların belirlenmesi
3. Kararsız anahtar noktaların elenmesi
4. Anahtar noktaların baskın yönlerinin hesaplanması
5. Her anahtar nokta için özellik tanımlayıcısının oluşturulması

SIFT, her anahtar nokta için 128 boyutlu bir özellik tanımlayıcısı oluşturur.

### 6.2. Trafik Levhalarında Kullanımı

- Farklı uzaklıklardan görüntülenen levhaların eşleştirilmesi
- Farklı yönlerde görüntülenen levhaların tanınması
- Referans levhalar ile kamera görüntülerinin karşılaştırılması

### 6.3. Avantajları

- Ölçek değişimlerine karşı dayanıklıdır.
- Görüntü düzlemindeki dönme değişimlerine karşı dayanıklıdır.
- Yerel ve ayırt edici özellikler oluşturur.

### 6.4. Dezavantajları

- Hesaplama maliyeti görece yüksektir.
- Gerçek zamanlı sistemlerde işlem süresini artırabilir.
- Düşük detaylı levhalarda yeterli anahtar nokta bulunamayabilir.
- Her görüntü için farklı sayıda tanımlayıcı üretebilir.

---

## 7. SURF (Speeded Up Robust Features)

SURF, SIFT algoritmasına alternatif olarak geliştirilen anahtar nokta tabanlı bir özellik çıkarım yöntemidir.

Hessian matrisi, integral görüntüler ve Haar dalgacıklarından yararlanır.

Standart SURF tanımlayıcısı 64 boyutludur.

### 7.1. Trafik Levhalarında Kullanımı

Farklı ölçeklerde ve yönlerde görüntülenen trafik levhalarının referans görüntülerle eşleştirilmesinde kullanılabilir.

### 7.2. Avantajları

- SIFT'e göre daha hızlı çalışmak amacıyla geliştirilmiştir.
- Ölçek ve dönme değişimlerine karşı dayanıklıdır.
- Yerel özelliklerin çıkarılmasını sağlar.

### 7.3. Dezavantajları

- Düşük çözünürlüklü görüntülerde performansı düşebilir.
- Anahtar nokta sayısı görüntüye göre değişebilir.
- OpenCV içerisindeki kullanılabilirliği kurulum ve derleme seçeneklerine bağlıdır.

---

## 8. ORB (Oriented FAST and Rotated BRIEF)

ORB, FAST anahtar nokta tespit algoritması ile yönlendirilmiş BRIEF özellik tanımlayıcısını birleştiren bir yöntemdir.

### 8.1. Çalışma Prensibi

1. FAST algoritması ile anahtar noktalar belirlenir.
2. Anahtar noktalar uygunluklarına göre değerlendirilir.
3. Anahtar noktaların yönleri hesaplanır.
4. Döndürülmüş BRIEF tanımlayıcıları oluşturulur.
5. Özellik eşleştirmesinde Hamming uzaklığı kullanılabilir.

Standart ORB tanımlayıcısı 256 bit, yani 32 bayt uzunluğundadır.

### 8.2. Trafik Levhalarında Kullanımı

- Gerçek zamanlı trafik levhası tanıma
- Araç kamerası görüntülerinin analizi
- Referans görüntüler ile levha eşleştirme
- Düşük işlem gücüne sahip sistemler

### 8.3. Avantajları

- Hesaplama maliyeti düşüktür.
- Özellik eşleştirme işlemi hızlıdır.
- Gerçek zamanlı uygulamalar için uygundur.

### 8.4. Dezavantajları

- Büyük ölçek ve perspektif değişimlerinde performansı düşebilir.
- Düşük detaylı görüntülerde yeterli anahtar nokta bulunamayabilir.

### 8.5. Anahtar Nokta Tabanlı Yöntemlerin Sınıflandırmada Kullanımı

SIFT, SURF ve ORB yöntemleri her görüntü için farklı sayıda anahtar nokta ve tanımlayıcı üretebilir.

SVM, KNN ve Random Forest gibi sabit boyutlu özellik vektörü bekleyen sınıflandırıcılarla kullanılabilmeleri için tanımlayıcıların sabit boyutlu bir temsile dönüştürülmesi gerekir.

Bu amaçla Bag of Visual Words (BoVW) gibi yöntemlerden yararlanılabilir.

---

## 9. Kenar Tabanlı Özellik Çıkarımı

Kenar tespiti, görüntüdeki piksel yoğunluğunun ani değişim gösterdiği bölgelerin belirlenmesi işlemidir.

Trafik levhalarının dış sınırlarının, iç sembollerinin ve yazılarının belirlenmesinde kullanılabilir.

### 9.1. Sobel

Görüntünün yatay ve dikey yönlerdeki yoğunluk değişimlerini birinci türev yaklaşımı ile hesaplar.

Yatay Sobel filtresi:

$$
K_x=
\begin{bmatrix}
-1 & 0 & 1 \\
-2 & 0 & 2 \\
-1 & 0 & 1
\end{bmatrix}
$$

Dikey Sobel filtresi:

$$
K_y=
\begin{bmatrix}
-1 & -2 & -1 \\
0 & 0 & 0 \\
1 & 2 & 1
\end{bmatrix}
$$

### 9.2. Prewitt

Sobel algoritmasına benzer şekilde yatay ve dikey yoğunluk değişimlerini hesaplar. Farklı filtre katsayıları kullanır.

### 9.3. Canny

Çok aşamalı bir kenar tespit algoritmasıdır.

Temel aşamaları:

1. Gaussian filtre ile gürültünün azaltılması
2. Gradyan büyüklüğü ve yönünün hesaplanması
3. Non-Maximum Suppression uygulanması
4. Çift eşikleme
5. Histerezis ile kenar takibi

### 9.4. Laplacian

Görüntünün ikinci türevini kullanarak yoğunluk değişimlerinin belirlenmesini sağlar.

### 9.5. Çıkarılabilecek Özellikler

Kenar tespit algoritmalarının çıktılarından aşağıdaki sayısal özellikler hesaplanabilir:

- Toplam kenar pikseli sayısı
- Kenar yoğunluğu
- Kenar yönü dağılımı
- Kontur uzunluğu
- Kapalı kontur sayısı

Kenar yoğunluğu:

$$
D=\frac{N_{edge}}{N_{total}}
$$

Kenar tespiti tek başına her zaman bir özellik vektörü oluşturmaz. Tespit edilen kenarlar üzerinden sayısal özelliklerin hesaplanması gerekir.

### 9.6. Avantajları

- Nesne sınırlarının belirlenmesini sağlar.
- Geometrik şekil analizini destekler.
- Hesaplama maliyeti genellikle düşüktür.

### 9.7. Dezavantajları

- Gürültü ve bulanıklıktan etkilenebilir.
- Arka plandaki nesneler gereksiz kenarlar oluşturabilir.
- Eşik ve filtre parametrelerine duyarlı olabilir.

---

## 10. Gabor Filtreleri

Gabor filtreleri, görüntü içerisindeki farklı yön ve frekanslara sahip desenlerin analiz edilmesinde kullanılır.

Farklı yönlerde ve frekanslarda filtreler uygulanarak görüntünün yerel doku özellikleri çıkarılabilir.

Gabor filtrelerinin yanıtlarından:

- Ortalama
- Standart sapma
- Enerji
- Filtre yanıtı büyüklüğü

gibi sayısal özellikler hesaplanabilir.

### 10.1. Trafik Levhalarında Kullanımı

- Sembollerin temsil edilmesi
- Yazı ve rakamların analizi
- Yönlü çizgilerin belirlenmesi
- Yerel doku özelliklerinin çıkarılması

### 10.2. Avantajları

- Yön ve frekans bilgilerini birlikte temsil eder.
- Yerel desenlerin analizinde etkilidir.

### 10.3. Dezavantajları

- Çok sayıda filtre kullanıldığında hesaplama maliyeti artar.
- Filtre parametrelerinin belirlenmesi gerekir.
- Yüksek boyutlu özellik vektörleri oluşturabilir.

---

## 11. CNN Tabanlı Özellik Çıkarımı

> **Proje notu:** CNN gibi derin öğrenme yöntemleri bu projenin **kapsamı dışındadır** (bkz. [Project_Overview.md](Project_Overview.md), Bölüm 7). Bu bölüm yalnızca geleneksel yöntemlerle karşılaştırma yapabilmek amacıyla bilgi olarak yer almaktadır.

CNN (Convolutional Neural Network), görüntülerden otomatik olarak özellik öğrenebilen bir derin öğrenme mimarisidir.

Geleneksel özellik çıkarım yöntemlerinden farklı olarak kullanılacak özellikler manuel olarak belirlenmek yerine eğitim sırasında öğrenilir.

### 11.1. Çalışma Prensibi

CNN katmanları genel olarak farklı seviyelerde özellikler öğrenebilir:

- İlk katmanlar: Kenarlar, renkler ve basit çizgiler
- Orta katmanlar: Geometrik şekiller ve yerel desenler
- Derin katmanlar: Karmaşık semboller ve nesneye özgü yapılar

Kullanılabilecek CNN mimarileri:

- VGG16
- ResNet
- MobileNet
- EfficientNet

Önceden eğitilmiş CNN modellerinin sınıflandırma katmanları kaldırılarak özellik çıkarıcı olarak kullanılmaları mümkündür.

Elde edilen özellik vektörleri SVM, KNN veya Random Forest gibi geleneksel makine öğrenmesi algoritmalarına da verilebilir.

### 11.2. Avantajları

- Özellikleri otomatik olarak öğrenir.
- Karmaşık görüntü yapılarını temsil edebilir.
- Yüksek sınıflandırma doğruluğu potansiyeline sahiptir.
- Transfer learning ile önceden eğitilmiş modellerden yararlanılabilir.

### 11.3. Dezavantajları

- Eğitim için yüksek işlem gücü gerekebilir.
- Yeterli ve çeşitli eğitim verisine ihtiyaç duyabilir.
- Öğrenilen özelliklerin yorumlanması geleneksel yöntemlere göre daha zordur.

---

## 12. Özellik Çıkarım Yöntemlerinin Karşılaştırılması

| Yöntem | Özellik türü | İşlem maliyeti | Temel kullanım amacı |
|---|---|---|---|
| Renk Histogramı | Renk | Düşük | Renk dağılımının temsil edilmesi |
| HSV tabanlı özellikler | Renk | Düşük | Renk gruplarının ayrılması |
| Kontur Analizi | Geometrik şekil | Düşük | Levha şeklinin belirlenmesi |
| Hu Moments | Geometrik şekil | Düşük | Şeklin momentlerle temsil edilmesi |
| Hough Transform | Geometrik yapı | Orta | Daire ve doğruların tespiti |
| HOG | Kenar ve gradyan | Orta | Sembol ve şekil analizi |
| LBP | Yerel doku | Düşük | Yerel desenlerin temsil edilmesi |
| SIFT | Anahtar noktalar | Yüksek | Ölçek ve dönme dayanımlı eşleştirme |
| SURF | Anahtar noktalar | Orta | Hızlı yerel özellik çıkarımı |
| ORB | Anahtar noktalar | Düşük | Gerçek zamanlı eşleştirme |
| Canny / Sobel | Kenar | Düşük-Orta | Nesne sınırlarının belirlenmesi |
| Gabor | Doku ve yön | Orta-Yüksek | Yönlü desenlerin analizi |
| CNN | Öğrenilen özellikler | Modele bağlı | Otomatik özellik öğrenimi |

Tablodaki işlem maliyetleri genel niteliktedir. Gerçek işlem süreleri görüntü boyutuna, algoritma parametrelerine, donanıma ve kullanılan uygulamaya göre değişebilir.

---

## 13. Proje Kapsamında Kullanılması Planlanan Yöntemler

Projenin Faz 3 aşamasında geleneksel görüntü işleme ve makine öğrenmesi yöntemlerinin birlikte kullanılması kapsamında aşağıdaki özellik çıkarım yöntemleri öncelikli olarak değerlendirilecektir:

1. HOG
2. HSV tabanlı renk histogramı
3. Geometrik özellikler

Bu yöntemlerin seçilme gerekçeleri:

- HOG ile levhaların iç sembolleri ve kenar yapıları temsil edilebilir.
- HSV renk histogramı ile levhaların renk dağılımları temsil edilebilir.
- Geometrik özellikler ile levhaların dış şekilleri temsil edilebilir.

Bu özelliklerin birlikte kullanılmasıyla trafik levhalarının farklı ayırt edici özelliklerinin tek bir özellik vektöründe temsil edilmesi amaçlanmaktadır.

LBP, SIFT, SURF, ORB ve Gabor yöntemleri alternatif veya karşılaştırmalı yöntemler olarak değerlendirilebilir. CNN tabanlı yöntemler proje kapsamı dışında olduğundan yalnızca literatür bilgisi olarak ele alınmıştır.

### 13.1. Özellik Birleştirme (Feature Fusion)

Farklı özellik çıkarım yöntemlerinden elde edilen özellik vektörlerinin birleştirilmesi işlemidir.

Önerilen birleşik özellik vektörü:

$$
F=[F_{HOG},F_{HSV},F_{Geo}]
$$

Burada:

- $F_{HOG}$: HOG özellik vektörü
- $F_{HSV}$: HSV renk histogramı
- $F_{Geo}$: Geometrik özellik vektörü
- $F$: Birleştirilmiş özellik vektörü

Örnek özellik boyutları:

| Özellik | Boyut |
|---|---:|
| HOG | 1764 |
| HSV histogramı (H: 16, S: 8, V: 8) | 32 |
| Geometrik özellikler | 7 |
| Toplam | 1803 |

Bu değerler örnek parametreler üzerinden hesaplanmıştır. Kesin özellik vektörü boyutu uygulama aşamasında belirlenecektir.

**Projedeki uygulama (`src/feature_extraction/features.py`):** Eğitim (`train_experiment`, `train_model`) ve hat (`integration/pipeline`) aynı fonksiyonu çağırır:

```python
from src.feature_extraction.features import extract_features, extract_features_batch
v = extract_features(kesit, ("hog", "hsv"))   # (1796,) float32
```

Gruplar `names` sırasıyla art arda eklenir; uzunluk sadece `names`'e bağlıdır. Gruplar: `hog` (1764), `hsv` (32), `shape` (7) → `hog + hsv` = 1796, `hog + hsv + shape` = **1803**. Hız (1.000 kesit): hog ~0,74 ms, hsv ~0,03 ms, shape ~0,09 ms, üçü birlikte ~0,91 ms/kesit.

**Deney (train+val gruplu CV, doğruluk):**

| Özellik | RF, ClearNoon b0 (1.592) | SVM, tüm koşullar (9.551) | RF, tüm koşullar (9.551) |
|---|---|---|---|
| shape (7) | 0,947 | – | – |
| hsv + shape (39) | 0,991 | – | – |
| hog + hsv (1796) | 0,992 | 0,995 | 0,995 |
| hog + hsv + shape (1803) | **0,995** | 0,995 | 0,995 |

Sadece 39 sayılık renk + şekil, 1796 sayılık HOG + renk kadar iyi. Üçü birlikte ClearNoon'da en iyisi; tüm koşullarda HOG + renk zaten %99,5'te olduğu için şekil ek kazanç getirmiyor (zarar da vermiyor). Ayrıntılı ablasyon Ceren ile yapılacak.

#### Sınıf bazında: hangi özellik hangi levhada işe yarıyor?

**Yöntem:** Tüm koşullar, yalnızca train + val, kısa kenar ≥ 20 px: 6.990 levha + 7.983 "levha değil" kesiti (`make_negatives --per-group 3`). Levha / rota gruplu 5 kat, bütün özelliklerde aynı katlar. RF 100 ağaç; SVM `C=4`, `gamma = 0,25 / özellik sayısı`. Tablolardaki F1, hem kaçırılan levhayı hem yanlış alarmı hesaba katar (1 en iyi).

RF, sınıf başına F1:

| Sınıf | hsv | shape | hsv + shape | hog | hog + hsv | hog + hsv + shape |
|---|---|---|---|---|---|---|
| Dur | 0,972 | 0,951 | **0,991** | 0,974 | 0,974 | 0,972 |
| Yol Ver | 0,868 | 0,920 | 0,955 | 0,964 | **0,968** | 0,966 |
| 30 | 0,928 | 0,834 | 0,953 | 0,972 | **0,976** | 0,974 |
| Yaya geçidi | 0,936 | 0,911 | 0,961 | 0,984 | 0,984 | **0,986** |
| Kasis | 0,870 | 0,891 | 0,951 | 0,978 | 0,979 | **0,980** |
| Levha değil | 0,953 | 0,917 | 0,968 | 0,977 | **0,979** | 0,978 |

SVM, sınıf başına F1:

| Sınıf | hsv | shape | hsv + shape | hog | hog + hsv | hog + hsv + shape |
|---|---|---|---|---|---|---|
| Dur | 0,960 | 0,925 | **0,986** | 0,984 | **0,986** | **0,986** |
| Yol Ver | 0,846 | 0,870 | 0,952 | 0,986 | **0,987** | **0,987** |
| 30 | 0,857 | 0,698 | 0,923 | 0,985 | **0,986** | **0,986** |
| Yaya geçidi | 0,868 | 0,739 | 0,940 | 0,990 | **0,991** | **0,991** |
| Kasis | 0,820 | 0,817 | 0,952 | **0,985** | **0,985** | **0,985** |
| Levha değil | 0,916 | 0,814 | 0,956 | 0,988 | **0,989** | **0,989** |

Toplam hatalar (kaçırılan: levhaya "levha değil" denmesi; yanlış alarm: "levha değil" kesitine levha denmesi; karışma: bir levhanın başka levha sanılması):

| Özellik | RF doğruluk | RF kaçırılan | RF yanlış alarm | RF karışma | SVM doğruluk | SVM kaçırılan | SVM yanlış alarm | SVM karışma |
|---|---|---|---|---|---|---|---|---|
| hsv (32) | 0,934 | 339 | 413 | 239 | 0,893 | 209 | 1.067 | 327 |
| shape (7) | 0,910 | 617 | 697 | 38 | 0,812 | 329 | 2.278 | 202 |
| hsv + shape (39) | 0,966 | 352 | 162 | 2 | 0,954 | 134 | 544 | 16 |
| hog (1764) | 0,975 | 367 | 2 | 0 | 0,987 | 189 | 5 | 0 |
| hog + hsv (1796) | 0,977 | 337 | 4 | 0 | 0,988 | 182 | 3 | 0 |
| hog + hsv + shape (1803) | 0,976 | 352 | 2 | 0 | 0,988 | 179 | 3 | 0 |

**Yorum:**
- **Renk, Yol Ver ile Kasis'i karıştırıyor:** RF'de 188, SVM'de 250 kesit. İkisi de kırmızı çerçeveli üçgen olduğu için renk histogramları benziyor. Şekil eklenince bu sayı 2 ve 12 oluyor; büyük olasılıkla üçgenin yönü sayesinde (Yol Ver ters, Kasis düz).
- **Şekil tek başına en çok 30'da zorlanıyor:** RF'de 299 "levha değil" kesiti 30 sanılıyor. Levha düz bir dikdörtgen; arka planda benzer şekiller çok.
- **Renk + şekil birbirini tamamlıyor:** yalnızca 39 sayıyla her sınıfta tek başına renkten ve tek başına şekilden iyi.
- **HOG levhaları birbirine hiç karıştırmıyor** ve yanlış alarmı çok az. Kalan hataların neredeyse tamamı kaçırılan levha.
- **HOG + renge şekil eklemek belirgin bir kazanç getirmiyor.** Ceren'in HOG + HSV seçimiyle uyumlu.
- Yukarıdaki 5 sınıflı deneyde hsv + shape, HOG + HSV'ye yakındı. "Levha değil" sınıfı eklenince fark açılıyor; asıl zorluk levhaları birbirinden değil, arka plandan ayırmak.

**Denenebilecek fikir:** Hattaki ön eleme yalnızca renk kullanıyor. Bu deneyde şekil eklemek RF'nin yanlış alarmını 413'ten 162'ye indiriyor, ama kaçırılan levhayı azaltmıyor (339 → 352) ve aday başına şekil hesabı süresi ekliyor. Ön elemenin kendi eşiğiyle ve uçtan uca **ölçülmedi**; ölçülmeden değiştirilmemeli.

### 13.2. Özellik Normalizasyonu

Farklı yöntemlerden elde edilen özellikler farklı değer aralıklarına sahip olabilir.

Özellikle SVM ve KNN algoritmalarında özellik ölçeklerinin dengelenmesi önemlidir.

Bu amaçla StandardScaler veya Min-Max Normalization kullanılabilir.

Standardizasyon formülü:

$$
z=\frac{x-\mu}{\sigma}
$$

Burada:

- $x$: Özellik değeri
- $\mu$: Eğitim verisinin özellik ortalaması
- $\sigma$: Eğitim verisinin standart sapması

Normalizasyon parametreleri yalnızca eğitim verisi üzerinden hesaplanmalı ve aynı parametreler doğrulama ve test verilerine uygulanmalıdır.

### 13.3. Proje Sınıflarına Uygulanması

Projede tanınacak sınıflar [Dataset_Classes.md](Dataset_Classes.md) dosyasında belirlenmiştir. Seçilen üç özellik türünün bu sınıfları nasıl ayırdığı aşağıda özetlenmiştir:

| ID | Sınıf | Renk (HSV histogramı) | Şekil (geometrik özellikler) | İç desen (HOG) |
|---|---|---|---|---|
| 0 | Levha değil | Değişken | Değişken | Değişken |
| 1 | Dur | Kırmızı | Sekizgen (8 köşe) | "STOP" yazısı |
| 2 | Yol Ver | Kırmızı / beyaz | Ters üçgen (3 köşe) | Kırmızı çerçeve içinde beyaz alan |
| 3 | 30 | Beyaz zemin, siyah yazı | Dikey dikdörtgen (4 köşe, en-boy oranı < 1) | "SPEED LIMIT 30" yazısı |
| 4 | Yaya geçidi | Mavi | Kare (4 köşe, en-boy oranı ≈ 1) | Yaya sembolü |
| 5 | Kasis | Kırmızı çerçeve | Üçgen (3 köşe) | Kasis sembolü |

Bu tabloya göre:

- **Renk**, kırmızı sınıfları (Dur, Yol Ver, Kasis) mavi Yaya geçidinden ve beyaz 30 levhasından ayırır.
- **Şekil**, aynı renkteki kırmızı sınıfları birbirinden ayırır: sekizgen Dur, üçgen Yol Ver ve Kasis.
- **Yol Ver ile Kasis** ikisi de kırmızı çerçeveli üçgendir. Bu iki sınıfı ayırmak için üçgenin yönü (ters / düz) ve HOG ile yakalanan iç sembol kullanılır.
- **30 levhası** renk ve şekil olarak diğer beyaz dikdörtgen tabelalara benzediğinden, ayırt edici bilgi büyük ölçüde HOG'dan gelir. Bu nedenle 30, ayrılması en zor sınıftır.
- **0 - Levha değil** sınıfı, tespit aşamasında levha sanılan ama hedef sınıflardan biri olmayan bölgeleri (park tabelası, trafik ışığı uyarısı, yanlış adaylar) kapsar. Üç özelliğin birlikte kullanılması bu yanlış adayların reddedilmesine de yardımcı olur.

---

## 14. Önerilen Sistem Akışı

```mermaid
flowchart TD
    A[CARLA Kamera Goruntusu] --> B[On Isleme]
    B --> C[Levha Tespiti ve ROI]
    C --> D[Boyutlandirma]
    D --> E[HOG]
    D --> F[HSV Renk Histogrami]
    D --> G[Geometrik Ozellikler]
    E --> H[Ozellik Birlestirme]
    F --> H
    G --> H
    H --> I[Ozellik Normalizasyonu]
    I --> J[Makine Ogrenmesi]
    J --> K[Trafik Levhasi Siniflandirma]
```

Sistem akışında CARLA simülasyonundan elde edilen kamera görüntüleri ön işleme aşamasından geçirilir.

Tespit edilen trafik levhasının ilgili görüntü bölgesi (Region of Interest - ROI) üzerinden özellikler çıkarılır.

Özellik çıkarım yöntemlerinden elde edilen sayısal vektörler birleştirilerek makine öğrenmesi algoritmalarına giriş olarak verilir.

Kullanılması planlanan sınıflandırma algoritmaları:

- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)

---

## 15. CARLA Simülasyonunda Değerlendirme

CARLA simülasyonunda trafik levhalarının farklı çevresel koşullarda görüntülenmesi sağlanabilir.

Özellik çıkarım yöntemlerinin aşağıdaki koşullarda değerlendirilmesi önerilmektedir:

- Gündüz
- Gece
- Güneşli hava
- Bulutlu hava
- Yağmurlu hava
- Sisli hava
- Farklı kamera uzaklıkları
- Farklı kamera açıları
- Farklı görüntü çözünürlükleri
- Kısmi örtülme durumları

Bu koşullar altında yöntemlerin renk, şekil, kenar ve sembol bilgilerini ne ölçüde koruyabildiği incelenebilir.

---

## 16. Deneysel Karşılaştırma Planı

Özellik çıkarım yöntemlerinin sınıflandırma performansına katkısını belirlemek amacıyla yöntemlerin ayrı ayrı ve birlikte değerlendirilmesi önerilmektedir.

| Deney | Kullanılan özellikler |
|---|---|
| Deney 1 | HOG |
| Deney 2 | HSV renk histogramı |
| Deney 3 | Geometrik özellikler |
| Deney 4 | HOG + HSV |
| Deney 5 | HOG + Geometrik özellikler |
| Deney 6 | HSV + Geometrik özellikler |
| Deney 7 | HOG + HSV + Geometrik özellikler |

Her özellik kombinasyonu SVM, Random Forest ve KNN algoritmaları ile test edilebilir.

Böylece toplam 21 temel özellik-sınıflandırıcı kombinasyonu karşılaştırılabilir.

Karşılaştırmaların adil olması için aynı eğitim, doğrulama ve test veri bölümleri kullanılmalıdır.

CARLA üzerinden ardışık kamera görüntüleri toplanması durumunda birbirine çok benzeyen görüntülerin hem eğitim hem test verisine dahil edilmesinden kaçınılmalıdır.

### 16.1. Performans Metrikleri

Sınıflandırma performansının değerlendirilmesinde:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Özellik çıkarım süresi
- Sınıflandırma süresi
- FPS (Frames Per Second)

metrikleri kullanılabilir.

Levha tespiti aşamasında ise IoU (Intersection over Union) gibi konumsal değerlendirme metriklerinden yararlanılabilir.

Deneysel sonuçlar uygulama ve test aşamaları tamamlandıktan sonra raporlanacaktır.

---

## 17. Kullanılabilecek Python Kütüphaneleri

| Kütüphane | Kullanım amacı |
|---|---|
| OpenCV | Görüntü işleme, HSV, kontur, kenar tespiti, HOG, SIFT, ORB |
| NumPy | Sayısal işlemler ve özellik vektörleri |
| scikit-image | HOG, LBP ve Gabor özellikleri |
| scikit-learn | Normalizasyon, sınıflandırma ve değerlendirme |
| Matplotlib | Görselleştirme |
| Pandas | Deneysel sonuçların kaydedilmesi |
| CARLA Python API | Simülasyon ve kamera görüntülerinin elde edilmesi |

---

## 18. Sonuç

Trafik levhalarının tanınmasında renk, geometrik şekil, kenar, doku ve yerel anahtar nokta tabanlı özellik çıkarım yöntemlerinden yararlanılabilir.

HOG, HSV renk histogramı ve geometrik özelliklerin birlikte kullanılması, trafik levhalarının farklı ayırt edici özelliklerinin temsil edilmesini sağlayabilir.

Proje kapsamında bu yöntemlerin ayrı ayrı ve birleştirilmiş özellik vektörleri halinde değerlendirilmesi planlanmaktadır.

En uygun özellik çıkarım yöntemi ve sınıflandırma algoritması, CARLA simülasyonunda gerçekleştirilecek deneysel çalışmalar sonucunda belirlenecektir.
