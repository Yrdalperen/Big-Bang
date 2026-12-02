# Klasik Görüntü İşleme ile Trafik Levhası Tespit Yöntemleri

## 1. Amaç ve Kapsam

Bu doküman, trafik levhalarının görüntüler üzerinde **klasik görüntü işleme** yöntemleriyle tespit edilmesinde kullanılan yaklaşımları inceler ve bu yaklaşımları projenin CARLA 0.9.16 ortamına ve levha sınıflarına göre yorumlar. Derin öğrenme yöntemleri (YOLO, CNN) kapsam dışıdır.

Tespit, görüntüde levha olabilecek bölgelerin (aday bölgelerin) bulunması işlemidir. Her aday için konum, renk grubu ve şekil bilgisi elde edilir.

Doküman, [Dataset_Classes.md](Dataset_Classes.md) dosyasında belirlenen sınıflar ve haritalar (Town15, Town07) esas alınarak hazırlanmıştır.

---

## 2. Projedeki Levhaların Tespit Açısından Özellikleri

| ID | Sınıf | Şekil | Renk | Tespit açısından not |
|---|---|---|---|---|
| 0 | Levha değil | – | – | Diğer tabelalar ve yanlış adaylar |
| 1 | Dur | Sekizgen | Kırmızı | Uzaktan daireye benzeyebilir |
| 2 | Yol Ver | Ters üçgen | Kırmızı / beyaz | Kasis ile aynı renk ve şekil ailesi |
| 3 | 30 | Dikey dikdörtgen | Beyaz zemin, siyah yazı | Renksiz (akromatik); en zor sınıf |
| 4 | Yaya geçidi | Kare | Mavi | Diğer mavi tabelalarla karışabilir |
| 5 | Kasis | Üçgen (sivri ucu yukarı) | Kırmızı çerçeve | Yol Ver ile aynı renk ve şekil ailesi |

Bu tablodan yöntem seçimini doğrudan etkileyen üç sonuç çıkar:

1. **Dairesel bir hedef sınıf yoktur.** Dairesel levhalara yönelik yöntemler (Hough daire dönüşümü, radyal simetri) bu proje için öncelikli değildir.
2. **Üç ayrı renk grubu vardır:** kırmızı (Dur, Yol Ver, Kasis), mavi (Yaya geçidi) ve beyaz (30). Her grup farklı bir tespit yolu gerektirir.
3. **Aynı renk ve şekle sahip sınıflar vardır.** Yol Ver ve Kasis'in ikisi de kırmızı üçgendir. 30 ve Yaya geçidi de haritadaki başka tabelalarla aynı renk ve şekle sahip olabilir (Bölüm 8).

---

## 3. Tespit Yöntemlerinin Grupları

Literatürde klasik tespit yöntemleri üç ana gruba ayrılır:

| Grup | Temel fikir | Güçlü yanı | Zayıf yanı |
|---|---|---|---|
| Renk tabanlı | Levhaların standart renklerini eşikleme ile ayırmak | Hızlı, basit | Işık ve hava değişimine duyarlı |
| Şekil tabanlı | Levhaların standart geometrik şekillerini bulmak | Renk bozulsa da şekil korunur | Örtülme ve perspektiften etkilenir |
| Öğrenme tabanlı | Kayan pencere üzerinde öğrenilmiş bir sınıflandırıcı çalıştırmak | Dayanıklı | Yavaş, etiketli veri gerektirir |

Uygulamada bu gruplar birlikte kullanılır: **renk ile aday bulunur, şekil ile doğrulanır.**

---

## 4. Renk Tabanlı Yöntemler

### 4.1. Renk Uzayları

| Renk uzayı | Açıklama | Projeye uygunluğu |
|---|---|---|
| RGB | Kanallar ışığa bağlı olarak birlikte değişir | Doğrudan eşikleme için uygun değil |
| Normalize RGB | Her kanal toplam parlaklığa bölünür (r = R / (R+G+B)) | Basit; düşük ışıkta gürültülü |
| **HSV** | Renk tonu (H), doygunluk (S) ve parlaklık (V) ayrıdır | **En uygun.** Kırmızı ve mavi H ile, beyaz S ve V ile ayrılabilir |
| YCbCr | Parlaklık (Y) ve renk farkı (Cb, Cr) ayrıdır | Kırmızı için Cr, mavi için Cb kullanılabilir |
| Lab | Algısal olarak dengeli renk uzayı | Işık değişimine daha dayanıklı; hesaplaması daha pahalı |

Projenin üç renk grubunu (kırmızı, mavi, beyaz) tek bir dönüşümle ayırabildiği için **HSV** temel renk uzayı olarak seçilir: `cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)`. OpenCV'de H 0–179, S ve V 0–255 aralığındadır.

> **CARLA notu:** Kamera görüntüsü BGRA formatında gelir. Dönüşümden önce alfa kanalı atılır: `bgr = arr.reshape(H, W, 4)[:, :, :3]`.

### 4.2. Renk Gruplarına Göre Maskeler

| Grup | Sınıflar | Eşik (başlangıç değeri) | Not |
|---|---|---|---|
| Kırmızı | Dur, Yol Ver, Kasis | H 0–10 **ve** H 170–179; S ≥ 90; V ≥ 60 | Kırmızı H ekseninin iki ucundadır; iki maske birleştirilir (`cv2.bitwise_or`) |
| Mavi | Yaya geçidi | H 100–130; S ≥ 90; V ≥ 50 | Gökyüzü de mavidir; yüksek doygunluk sınırı ile ayrılır |
| Beyaz | 30 | S ≤ 40; V ≥ 170 | Gökyüzü, bina ve yol çizgileri de beyazdır; tek başına yeterli değildir |

Eşikler başlangıç değerleridir; CARLA görüntülerindeki levha piksellerinin H, S, V değerlerine bakılarak ayarlanır.

### 4.3. Beyaz (Akromatik) Levhalar

30 levhası renksizdir ve beyaz maske sahnedeki tüm açık renkli yüzeyleri yakalar. Bu nedenle 30 için renk tek başına kullanılmaz; kenar tabanlı yöntemlerle birleştirilir (Bölüm 6).

### 4.4. Renk Yöntemlerinin Zayıflıkları

- Gün batımında görüntü kırmızıya kayar; kırmızı maske büyür.
- Gece ve yağmurda doygunluk düşer; levhalar maskeden kaybolabilir.
- Sahnede aynı renkte başka nesneler (kırmızı araç, mavi gökyüzü, beyaz bina) bulunur.

Bu nedenle renk maskesi **aday üretmek** için kullanılır; adayın levha olup olmadığına şekil ile karar verilir.

---

## 5. Şekil Tabanlı Yöntemler

### 5.1. Morfolojik İşlemler

Renk maskesindeki gürültü ve kopukluklar kontur bulunmadan önce giderilir.

| İşlem | Etkisi | OpenCV |
|---|---|---|
| Açma (opening) | Küçük gürültü noktalarını siler | `cv2.morphologyEx(m, cv2.MORPH_OPEN, k)` |
| Kapama (closing) | Çerçevedeki küçük kopuklukları ve delikleri kapatır | `cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)` |

Uzaktaki levhaların çerçevesi birkaç piksel kalınlığındadır; büyük çekirdek levhayı tamamen silebilir. Bu nedenle küçük çekirdek (3×3 veya 5×5) tercih edilir.

### 5.2. Kontur Analizi ve Geometrik Ölçüler

Konturlar `cv2.findContours` ile bulunur ve her kontur için şu ölçüler hesaplanır:

| Ölçü | Formül | Kullanım |
|---|---|---|
| Alan | A | Çok küçük adayları eler |
| En-boy oranı | w / h | Kare, dikey dikdörtgen ve diğerlerini ayırır |
| Doluluk (extent) | A / (w·h) | Üçgen ≈ 0.5, sekizgen ≈ 0.83, kare ≈ 1.0 |
| Katılık (solidity) | A / A_hull | Düzensiz, girintili şekilleri eler |
| Dairesellik | 4πA / P² | Sekizgen ≈ 0.95, kare ≈ 0.79, üçgen ≈ 0.60 |
| Köşe sayısı | `cv2.approxPolyDP(c, 0.02·P, True)` | 3 = üçgen, 4 = kare / dikdörtgen, 8 = sekizgen |

Köşe sayısı uzak ve küçük levhalarda güvenilir değildir; 20 piksellik bir sekizgen 6 veya 7 köşe verebilir. Bu nedenle köşe sayısı tek başına değil, dairesellik ve doluluk ile birlikte değerlendirilir.

### 5.3. Projenin Sınıflarına Göre Şekil Kuralları

| Sınıf | Renk maskesi | Köşe | En-boy (w/h) | Ek kural |
|---|---|---|---|---|
| Dur | Kırmızı | 7–9 | 0.8–1.2 | Dairesellik > 0.85 |
| Yol Ver | Kırmızı | 3 | 0.9–1.4 | Sivri uç **aşağıda** |
| Kasis | Kırmızı | 3 | 0.9–1.4 | Sivri uç **yukarıda** |
| Yaya geçidi | Mavi | 4 | 0.8–1.2 | Doluluk > 0.8 |
| 30 | Beyaz + kenar | 4 | ≈ 0.6–0.95 (dikey) | İçinde koyu yazı pikselleri |

Aralıklar başlangıç değerleridir.

### 5.4. Hough Dönüşümü

- **Hough doğru dönüşümü** (`cv2.HoughLinesP`), üçgen ve dikdörtgen kenarlarını doğrulamak için yardımcı yöntem olarak kullanılabilir.
- **Hough daire dönüşümü** ve **radyal simetri** dairesel levhalar için geliştirilmiştir; projede dairesel sınıf bulunmadığından kullanılmaz.

---

## 6. Kenar ve Bölge Tabanlı Yöntemler

### 6.1. Kenar Tabanlı Dikdörtgen Arama

Renk bilgisinin yetersiz kaldığı beyaz levhalar için kullanılır.

1. Görüntü gri tona çevrilir ve hafifçe bulanıklaştırılır (`cv2.GaussianBlur`).
2. Canny ile kenarlar bulunur (`cv2.Canny`).
3. Kapalı, dışbükey ve 4 köşeli konturlar aranır.
4. Dikey en-boy oranına sahip ve içi büyük ölçüde beyaz olan dikdörtgenler aday olarak alınır.

Projede **30** levhasının ana tespit yolu budur.

### 6.2. MSER (Maximally Stable Extremal Regions)

MSER, farklı eşik değerlerinde şeklini koruyan bölgeleri bulur (`cv2.MSER_create`). Levhalar düzgün renkli ve keskin sınırlı yüzeyler olduğu için kararlı bölgeler oluşturur.

- Gri görüntüde çalıştırıldığında beyaz zemin ve üzerindeki koyu yazılar ayrı kararlı bölgeler verir; bu nedenle 30 levhası için kenar tabanlı aramaya güçlü bir alternatiftir.
- Renkli levhalarda renk maskesine alternatif aday üretici olarak kullanılabilir.
- Renk eşiğine göre ışık değişimine daha az duyarlıdır, ancak daha fazla aday üretir; sonrasında şekil kuralları uygulanmalıdır.

---

## 7. Öğrenme Tabanlı Tespit

Görüntü üzerinde farklı ölçeklerde kayan bir pencere gezdirilir. Her pencereden HOG gibi özellikler çıkarılır ve bir sınıflandırıcı (ör. doğrusal SVM) "levha / levha değil" kararı verir. Haar özellikleri ile kaskad sınıflandırıcılar da bu gruptadır.

Bu yöntemler renk ve şekil kurallarına göre daha dayanıklıdır, ancak 1280×720 görüntüde binlerce pencerenin taranmasını gerektirdiği için yavaştır. Projede levhaların renk ve şekil açısından belirgin olması nedeniyle tespit için renk ve şekil tabanlı yöntemler yeterlidir; kayan pencere yaklaşımı yalnızca karşılaştırma amaçlı ele alınabilir.

---

## 8. Aynı Renk ve Şekle Sahip Levhaların Ayırt Edilmesi

Renk ve dış şekil bazı sınıfları ayırmaya yetmez. Bu durumlarda levhanın **yönü** ve **iç içeriği** ek ipucu olarak kullanılır.

### 8.1. İç Bölgenin Çıkarılması

İç içerik ölçülerinden önce levhanın çerçevesi atılır:

1. Kontur doldurularak levha maskesi oluşturulur: `cv2.drawContours(mask, [c], -1, 255, thickness=-1)`.
2. Maske, çerçeve kalınlığı kadar aşındırılır (`cv2.erode`); başlangıç için levha boyutunun %10–15'i.
3. Kalan bölge Otsu yöntemiyle ikilileştirilir: `cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)`.

### 8.2. Yol Ver ve Kasis

İkisi de kırmızı üçgendir.

**Üçgenin yönü:** Üçgenin ağırlık merkezi, sivri ucun karşısındaki kenara daha yakındır.

- Ağırlık merkezi: `M = cv2.moments(c)`, `cy = M["m01"] / M["m00"]`
- `cy` kutunun dikey merkezinin (`y + h/2`) **altındaysa** sivri uç yukarıdadır → **Kasis**
- `cy` kutunun dikey merkezinin **üstündeyse** sivri uç aşağıdadır → **Yol Ver**

Bu ölçü renkten bağımsız olduğu için ışık değişimine dayanıklıdır ve iki sınıfı ayırmanın en güvenilir yoludur.

**İç içerik:** Yol Ver'in iç bölgesi büyük ölçüde açık renklidir; Kasis'in iç bölgesinde koyu bir sembol bulunur. İç bölgedeki koyu piksel oranı ikinci bir doğrulama olarak kullanılır.

### 8.3. 30 ve Diğer Beyaz Dikdörtgen Tabelalar

- **En-boy oranı:** 30 levhası dikey bir dikdörtgendir.
- **Koyu piksel oranı:** "SPEED LIMIT 30" yazısı iç bölgenin belirli bir oranını kaplar; hiç yazı içermeyen veya tamamen koyu adaylar elenir.
- **Yatay izdüşüm profili:** İkili görüntüde her satırdaki koyu piksel sayısı hesaplanır. 30 levhasında üstte küçük yazı ("SPEED LIMIT"), altta büyük rakam ("30") bulunduğundan profil karakteristik bir desen gösterir.
- **Bağlı bileşenler:** İç bölgedeki koyu bileşenlerin (harf ve rakam) sayısı ve boyutları ayırt edicidir (`cv2.connectedComponentsWithStats`).

### 8.4. Yaya Geçidi ve Diğer Mavi Tabelalar

- İç bölgedeki açık renkli sembolün oranı ve konumu hesaplanır.
- Haritadaki diğer mavi tabelaların görünümü CARLA görüntülerinden kontrol edilerek ayırt edici ölçü seçilir.

### 8.5. Dur ve Diğer Kırmızı Tabelalar

- Yakın mesafede köşe sayısı (8) ayırt edicidir.
- Uzak mesafede sekizgen daireye yakın görünür; iç bölgedeki beyaz yazı ("STOP") piksellerinin oranı ek ipucu olarak kullanılır.

### 8.6. Perspektif Düzeltme

Levha kameraya açılı durduğunda kare yamuk, üçgen çarpık görünür ve iç içerik ölçüleri bozulur. Köşeleri bulunan adaylarda perspektif dönüşümü uygulanarak levha karşıdan görünür hâle getirilir:

- 4 köşe (kare, dikdörtgen): `cv2.getPerspectiveTransform` + `cv2.warpPerspective`
- 3 köşe (üçgen): `cv2.getAffineTransform` + `cv2.warpAffine`

---

## 9. Proje İçin Önerilen Tespit Yaklaşımı

Bölüm 2–8'deki yöntemler projenin sınıflarına göre değerlendirildiğinde en uygun yaklaşım, **her renk grubu için ayrı aday üretip ortak şekil kurallarıyla doğrulamaktır.**

### 9.1. Renk Gruplarına Göre Yöntem Seçimi

| Renk grubu | Sınıflar | Aday üretme | Doğrulama |
|---|---|---|---|
| Kırmızı | Dur, Yol Ver, Kasis | HSV kırmızı maske (iki aralık) | Kontur ölçüleri; üçgenlerde yön; iç içerik |
| Mavi | Yaya geçidi | HSV mavi maske | Kare şekil kuralları; iç sembol |
| Beyaz | 30 | Canny + dikdörtgen arama (alternatif: MSER) | Dikey en-boy oranı; iç yazı ölçüleri |

**Gerekçeler:**

- Kırmızı ve mavi levhalar yüksek doygunlukludur; HSV maskesi bu levhaları hızlı ve basit şekilde ayırır.
- Beyaz levhada renk bilgisi ayırt edici değildir; levhayı belirleyen şey dikdörtgen sınırı ve içindeki yazıdır. Bu nedenle kenar ve bölge tabanlı yöntemler seçilir.
- Projede dairesel sınıf olmadığından Hough daire ve radyal simetri gibi yöntemlere gerek yoktur.
- Yol Ver ile Kasis arasındaki fark geometrik bir özellik (üçgenin yönü) ile ayrılabildiğinden, bu ayrım tespit aşamasında yapılabilir.

### 9.2. Tespit Akışı

```
Kamera karesi (BGRA → BGR)
  │
  ├─► HSV ─► Kırmızı maske ─► Morfoloji ─► Kontur ─► Şekil kuralları ─► Dur / Yol Ver / Kasis adayları
  │                                                  (üçgen yönü)
  ├─► HSV ─► Mavi maske ───► Morfoloji ─► Kontur ─► Şekil kuralları ─► Yaya geçidi adayları
  │
  └─► Gri ─► Canny ─────────────────────► Kontur ─► Dikdörtgen + iç yazı ─► 30 adayları
```

Her aday için sınırlayıcı kutu, renk grubu, şekil (sekizgen / üçgen-yukarı / üçgen-aşağı / kare / dikdörtgen) ve geometrik ölçüler elde edilir.

### 9.3. Koşula Bağlı Destekleyici Teknikler

Aşağıdaki teknikler temel akışın parçası değildir; belirtilen durumlarda akışa eklenir:

| Teknik | Ne zaman gerekir | Yöntem |
|---|---|---|
| Ön işleme | Gece, yağmur, gün batımı gibi düşük kontrastlı koşullar | Gaussian bulanıklaştırma; V kanalında CLAHE (`cv2.createCLAHE`) |
| ROI (ilgi bölgesi) | Gökyüzü ve yol yüzeyi çok sayıda yanlış aday üretiyorsa | Görüntünün yalnızca levhaların bulunabileceği bölgesi işlenir |
| Perspektif düzeltme | Levhalar kameraya açılı göründüğünde | Bölüm 8.6 |
| Zamansal doğrulama | Sürekli video akışında tespitin kareden kareye değişmesi | Aday birkaç ardışık karede görülmeden kabul edilmez |

### 9.4. Başlangıç Parametreleri

| Parametre | Değer |
|---|---|
| Görüntü boyutu | 1280×720 |
| Kırmızı | H 0–10 ve 170–179, S ≥ 90, V ≥ 60 |
| Mavi | H 100–130, S ≥ 90, V ≥ 50 |
| Beyaz | S ≤ 40, V ≥ 170 |
| Morfoloji çekirdeği | 3×3 veya 5×5 |
| Minimum aday boyutu | Dar kenar ≥ 15 piksel |
| `approxPolyDP` ε | 0.02 × çevre |
| Çerçeve aşındırma | Levha boyutunun %10–15'i |

---

## 10. Yöntemlerin Karşılaştırması

| Yöntem | Hız | Işık dayanımı | Projedeki rolü |
|---|---|---|---|
| HSV renk eşikleme | Çok hızlı | Düşük–orta | Kırmızı ve mavi sınıflar için aday üretici |
| Kontur + geometrik ölçüler | Hızlı | Orta | Tüm sınıflar için şekil doğrulama |
| Üçgen yönü (ağırlık merkezi) | Çok hızlı | Yüksek | Yol Ver / Kasis ayrımı |
| İç içerik ölçüleri | Hızlı | Orta | Aynı şekilli sınıfları ve yanlış adayları ayırma |
| Canny + dikdörtgen arama | Hızlı | Orta–yüksek | 30 levhası için aday üretici |
| MSER | Orta | Orta–yüksek | Beyaz ve renkli levhalar için alternatif aday üretici |
| Hough doğru | Orta | Orta | Kenar doğrulama (yardımcı) |
| Hough daire / radyal simetri | Orta | Yüksek | Dairesel sınıf olmadığından kullanılmaz |
| Kayan pencere + HOG/SVM | Yavaş | Yüksek | Karşılaştırma amaçlı |

---

## 11. Kaynaklar

- A. Møgelmose, M. M. Trivedi, T. B. Moeslund, "Vision-Based Traffic Sign Detection and Analysis for Intelligent Driver Assistance Systems: Perspectives and Survey," *IEEE Transactions on Intelligent Transportation Systems*, 13(4), 2012.
- Y. Saadna, A. Behloul, "An Overview of Traffic Sign Detection and Classification Methods," *International Journal of Multimedia Information Retrieval*, 2017.
- J. Greenhalgh, M. Mirmehdi, "Traffic Sign Recognition Using MSER and Random Forests," *EUSIPCO*, 2012.
- N. Barnes, A. Zelinsky, L. Fletcher, "Real-Time Speed Sign Detection Using the Radial Symmetry Detector," *IEEE Transactions on Intelligent Transportation Systems*, 2008.
- G. Loy, N. Barnes, "Fast Shape-Based Road Sign Detection for a Driver Assistance System," *IEEE/RSJ IROS*, 2004.
- J. Matas, O. Chum, M. Urban, T. Pajdla, "Robust Wide Baseline Stereo from Maximally Stable Extremal Regions," *BMVC*, 2002.
- J. Canny, "A Computational Approach to Edge Detection," *IEEE TPAMI*, 1986.
- CARLA 0.9.16 Dokümantasyonu: https://carla.readthedocs.io/en/0.9.16/
- OpenCV Dokümantasyonu: https://docs.opencv.org/
