# CARLA Tabanlı Trafik Levhası Tespit ve Tanıma Sistemi

## 1. Proje Hakkında

Bu proje, CARLA otonom sürüş simülatörü içerisinde klasik görüntü işleme teknikleri ve geleneksel makine öğrenmesi algoritmalarını kullanarak gerçek zamanlı bir trafik levhası tespit ve tanıma sistemi geliştirmeyi amaçlamaktadır.

Projenin temel amacı, YOLO ve CNN gibi derin öğrenme yaklaşımlarına başvurmadan trafik levhalarının görüntüler üzerinden tespit edilmesini ve sınıflandırılmasını sağlamaktır.

Geliştirilecek sistemde CARLA simülasyon ortamındaki kamera sensörlerinden elde edilen RGB görüntüleri OpenCV kullanılarak işlenecektir. Görüntülerden çıkarılan görsel özellikler, farklı makine öğrenmesi algoritmalarının eğitilmesi ve karşılaştırılması amacıyla kullanılacaktır.

Ayrıca sistemin başarısı; farklı ışık koşulları, hava durumları, görüş mesafeleri, kamera açıları ve görüntü kaliteleri altında değerlendirilecektir.

## 2. Problem Tanımı

Trafik levhalarının doğru ve zamanında algılanması, otonom sürüş sistemlerinin çevresini anlamlandırabilmesi açısından önemli bir gereksinimdir. Hız sınırları, dur işaretleri ve diğer trafik düzenlemelerinin doğru tanınması trafik güvenliği açısından kritik öneme sahiptir.

Ancak trafik levhalarının görüntüler üzerinden tespit edilmesi ve sınıflandırılması her zaman kolay değildir. Işık değişimleri, olumsuz hava koşulları, kamera açısı, levhanın kameraya olan uzaklığı, kısmi örtülme ve görüntü çözünürlüğü gibi faktörler sistemin başarısını olumsuz etkileyebilir.

Bu proje kapsamında, derin öğrenme yöntemleri kullanılmadan klasik görüntü işleme teknikleri ve geleneksel makine öğrenmesi algoritmaları bir araya getirilerek bu problemlerin çözülmesi hedeflenmektedir.

**Temel Araştırma Sorusu:**

Farklı çevresel koşullar, klasik görüntü işleme ve makine öğrenmesi tabanlı trafik levhası tespit ve tanıma sisteminin doğruluğunu, sınıflandırma başarısını ve gerçek zamanlı çalışma performansını nasıl etkilemektedir?

## 3. Önerilen Sistem Mimarisi

Geliştirilecek sistem aşağıdaki aşamalardan oluşacaktır:

1. **Simülasyon Ortamı:** CARLA kullanılarak trafik levhalarının, araçların ve çevresel koşulların bulunduğu sanal sürüş ortamı oluşturulacaktır.
2. **Görüntü Toplama:** Simülasyondaki kamera sensörlerinden RGB görüntüleri elde edilecektir.
3. **Görüntü İşleme ve Tespit:** OpenCV yöntemleriyle trafik levhası olabilecek bölgeler belirlenecektir.
4. **Özellik Çıkarımı:** Tespit edilen bölgelerden HOG, renk histogramları ve geometrik özellikler çıkarılacaktır.
5. **Makine Öğrenmesi ile Sınıflandırma:** Çıkarılan özellikler geleneksel makine öğrenmesi algoritmalarına aktarılacaktır.
6. **Tanıma Çıktısı:** Trafik levhasının sınıfı, görüntü içerisindeki konumu ve tahmin güveni üretilecektir.
7. **Performans Değerlendirmesi:** Tespit, sınıflandırma ve gerçek zamanlı çalışma performansı ölçülecektir.

## 4. Kullanılacak Teknolojiler ve Yöntemler

### Simülasyon ve Geliştirme
- CARLA Simülatörü
- Python
- OpenCV
- NumPy

### Görüntü İşleme Teknikleri
- Renk Uzayı Dönüşümleri (RGB, HSV, Grayscale)
- Gaussian Blur
- Thresholding ve Renk Segmentasyonu
- Canny Kenar Tespiti
- Contour Detection
- Geometrik Şekil Analizi
- ROI (İlgi Bölgesi) Çıkarımı

### Özellik Çıkarımı

Özellik çıkarımı, tespit edilen levha bölgesini (ROI) sınıflandırıcının kullanabileceği sabit boyutlu sayısal bir vektöre dönüştürür. Projede levhanın üç farklı ayırt edici yönünü temsil eden üç yöntem birlikte kullanılacaktır:

| Yöntem | Neyi temsil eder | Proje sınıflarında ne işe yarar |
|---|---|---|
| **HSV renk histogramı** | Renk dağılımı (ışıktan daha az etkilenmesi için HSV uzayında) | Kırmızı levhaları (Dur, Yol Ver, Kasis) mavi Yaya geçidinden ve beyaz 30 levhasından ayırır |
| **Geometrik özellikler** | Dış şekil: alan, çevre, köşe sayısı, en-boy oranı, dairesellik, doluluk (extent), dışbükeylik (solidity) | Aynı renkteki levhaları şekilden ayırır: sekizgen Dur, ters üçgen Yol Ver, üçgen Kasis |
| **HOG** | Kenar ve gradyan yönlerinin dağılımı, yani iç sembol ve yazılar | 30 levhasını içindeki "SPEED LIMIT 30" yazısıyla diğer beyaz dikdörtgen tabelalardan ayırır (en zor sınıf) |

**Özellik birleştirme (feature fusion):** Üç vektör uç uca eklenerek tek vektör oluşturulur: $F = [F_{HOG}, F_{HSV}, F_{Geo}]$. Örnek parametrelerle (64×64 görüntü, 8×8 hücre, 2×2 blok, 9 yön kutusu; HSV için H:16, S:8, V:8 kutu) boyutlar şöyledir. Kesin değerler uygulama aşamasında belirlenecektir.

| Özellik | Boyut |
|---|---:|
| HOG | 1764 |
| HSV histogramı | 32 |
| Geometrik özellikler | 7 |
| **Toplam** | **1803** |

**Normalizasyon:** Özelliklerin değer aralıkları farklı olduğundan (özellikle SVM ve KNN için) standartlaştırma uygulanacaktır: $z = (x - \mu) / \sigma$. Ortalama ve standart sapma **yalnızca eğitim verisinden** hesaplanır, aynı değerler test verisine uygulanır.

**Deney planı:** Her özelliğin katkısını ölçmek için 7 özellik kombinasyonu × 3 sınıflandırıcı (SVM, Random Forest, KNN) = 21 kombinasyon aynı eğitim/test bölümleriyle karşılaştırılacaktır.

| Deney | Özellikler |
|---|---|
| 1 / 2 / 3 | HOG / HSV / Geometrik (tek başına) |
| 4 / 5 / 6 | HOG+HSV / HOG+Geometrik / HSV+Geometrik |
| 7 | HOG + HSV + Geometrik |

**Değerlendirilen diğer yöntemler:**

| Yöntem | Tür | Maliyet | Projedeki yeri |
|---|---|---|---|
| Hu momentleri | Şekil (7 değer, ölçek/dönme değişmez) | Düşük | Geometrik özelliklere eklenebilecek alternatif |
| Hough dönüşümü | Daire/doğru tespiti | Orta | Sınıflarımızda dairesel levha olmadığından öncelikli değil |
| LBP | Yerel doku | Düşük | Karşılaştırma için aday |
| Gabor filtreleri | Yönlü doku | Orta-Yüksek | Karşılaştırma için aday |
| Canny / Sobel kenar özellikleri | Kenar yoğunluğu, kenar yönü | Düşük | Tespit aşamasında zaten kullanılıyor; özellik olarak HOG kapsıyor |
| SIFT / SURF / ORB | Anahtar noktalar | Yüksek / Orta / Düşük | Değişken sayıda tanımlayıcı ürettikleri için SVM/RF/KNN ile ancak Bag of Visual Words ile kullanılabilir |
| CNN tabanlı özellikler | Öğrenilen özellikler | Modele bağlı | **Kapsam dışı** (bkz. Bölüm 7); yalnızca karşılaştırma bilgisi olarak incelendi |

Uygulama için OpenCV ve NumPy'a ek olarak scikit-image (HOG, LBP), scikit-learn (normalizasyon, sınıflandırma, metrikler) ve pandas (sonuç tabloları) gerekecektir.

### Makine Öğrenmesi Algoritmaları

Aşağıdaki algoritmaların sınıflandırma performansları karşılaştırılacaktır:

- SVM (Destek Vektör Makineleri)
- Random Forest (Rastgele Orman)
- KNN (K-En Yakın Komşu)

### Performans Değerlendirme Metrikleri
- Accuracy (Doğruluk)
- Precision (Kesinlik)
- Recall (Duyarlılık)
- F1-Score
- Confusion Matrix (Karmaşıklık Matrisi)
- IoU (Kesişim / Birleşim Oranı)
- FPS (Saniyedeki Kare Sayısı)
- İşlem Gecikmesi

## 5. Deneysel Tasarım

Sistemin farklı çevresel koşullar altındaki başarısını değerlendirmek amacıyla CARLA simülasyon ortamında çeşitli deneyler gerçekleştirilecektir.

Planlanan deney değişkenleri:

| Değişken | Deney Koşulları |
|---|---|
| Hava Durumu | Açık, Bulutlu, Islak, Yağmurlu |
| Işık Koşulları | Gündüz, Gün Batımı, Gece |
| Görüş Mesafesi | Yakın, Orta, Uzak |
| Kamera Açısı | Farklı görüş açıları |
| Görüntü Çözünürlüğü | Birden fazla çözünürlük |

Bu deneylerle çevresel değişkenlerin hem trafik levhası tespitine hem de sınıflandırma başarısına etkisi incelenecektir.

CARLA tarafından sağlanan Ground Truth bilgileri, veri setinin etiketlenmesi ve sistem performansının bağımsız olarak değerlendirilmesi amacıyla kullanılacaktır. Semantic Segmentation ve diğer uygun simülasyon verileri, RGB tabanlı tanıma algoritmasının girdisi olarak kullanılmayacaktır.

Eğitim ve test verileri, veri sızıntısını önlemek amacıyla farklı simülasyon oturumları, rotalar veya çevresel koşullar dikkate alınarak ayrılacaktır.

## 6. Projenin Hedefleri

- Klasik görüntü işleme yöntemleriyle trafik levhası tespit sistemi geliştirmek.
- Tespit edilen trafik levhalarından anlamlı görsel özellikler çıkarmak.
- Birden fazla geleneksel makine öğrenmesi algoritmasını eğitmek ve karşılaştırmak.
- Görüntü işleme ve makine öğrenmesini birleştiren bütünleşik bir sistem geliştirmek.
- Farklı çevresel koşulların sistem performansına etkisini incelemek.
- Tespit doğruluğunu, sınıflandırma başarısını ve gerçek zamanlı çalışma performansını değerlendirmek.
- Klasik görüntü işleme ve makine öğrenmesi yöntemlerinin güçlü ve zayıf yönlerini analiz etmek.

## 7. Proje Kapsamı ve Sınırları

Proje, klasik görüntü işleme ve geleneksel makine öğrenmesi yöntemlerine odaklanmaktadır.

YOLO, CNN tabanlı nesne tespit sistemleri ve sinir ağı tabanlı sınıflandırma gibi derin öğrenme yöntemleri mevcut proje kapsamının dışındadır.

Bu çalışmanın amacı tam kapsamlı bir otonom sürüş kontrol sistemi geliştirmek değildir. Temel odak noktası CARLA simülasyon ortamında trafik levhalarının tespit edilmesi, tanınması ve sistem performansının deneysel olarak değerlendirilmesidir.

## 8. Beklenen Çıktılar

Proje sonunda klasik görüntü işleme teknikleri ve geleneksel makine öğrenmesi algoritmalarını birleştiren çalışan bir trafik levhası tespit ve tanıma prototipi geliştirilmesi hedeflenmektedir.

Bununla birlikte farklı makine öğrenmesi algoritmalarının karşılaştırılması ve değişen çevresel koşulların sistem performansına etkisinin deneysel olarak incelenmesi amaçlanmaktadır.

Elde edilecek sonuçlar, klasik görüntü işleme ve makine öğrenmesi yöntemlerinin trafik levhası tanıma problemindeki yeteneklerini, sınırlılıklarını ve uygulanabilirliğini ortaya koyacaktır.

## 9. Proje Geliştirme Durumu

**Mevcut Aşama:** Proje Planlama ve Teknik Keşif

Proje henüz başlangıç aşamasındadır. Simülasyon ortamının incelenmesi, veri toplama altyapısının hazırlanması, görüntü işleme yöntemlerinin geliştirilmesi ve makine öğrenmesi bileşenlerinin oluşturulması aşamalı olarak gerçekleştirilecektir.