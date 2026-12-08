# Görüntü işleme: tespit parametrelerinin gerekçeleri

Bu dosya, `image_processing.json` içindeki değerlerin **neden** seçildiğini anlatır.
JSON'daki bir değer değişirse bu dosya da aynı commit'te güncellenir.

## 1. Nasıl ölçüldü?

**Veri:** Temel set (ClearNoon, blur yok `b0`): 47 oturum, 4.700 kare, 202 levha.

**Ayrım:** `docs/Dataset_Kullanim.md` kural 1'e göre levhalar `key`'e göre ayrıldı
(`GroupShuffleSplit`, `groups=key`). Kılavuzda belirtilmeyen ve burada seçilen ayarlar:

- Her sınıf kendi içinde ayrı bölündü (her sınıftan levha her iki tarafa da düşsün diye).
- `test_size=0.3`, `random_state=42`
- Sonuç: 139 ayar levhası, 63 test levhası.
- Liste: `experiments/configs/levha_ayrimi.json`. Üreten kod: `experiments/scripts/ayrim_olustur.py`.

| Sınıf | Ayar | Test |
|---|---|---|
| dur | 14 | 7 |
| hiz_30 | 45 | 20 |
| kasis | 22 | 10 |
| yaya_gecidi | 27 | 12 |
| yol_ver | 31 | 14 |

**Bütün değerler sadece ayar levhalarıyla seçildi. Test levhaları hiç ölçülmedi.**

**Ölçüt, "bulunabilirlik":** Maske ya da aday yöntemi **bütün kareye** uygulanır ve ortaya
çıkan bölgelerin sınır kutuları alınır. Bu kutulardan biri levhanın etiket kutusuyla
IoU ≥ 0,5 veriyorsa levha "bulunabilir" sayılır.

- Etiketler sadece sonucu kontrol etmek için kullanıldı. Tespit etiketlere bakmaz.
- IoU 0,5 bir çalışma değeridir. Projenin değerlendirme eşiği farklıysa ölçümler onunla tekrarlanır.
- Bütün tablolar `experiments/scripts/measure_image_processing.py` ile üretildi. Her tablonun altında
  onu üreten komut yazıyor.
- Bu bir **aşama ölçümüdür:** "aday üretme aşaması levhayı yakalayabiliyor mu?" sorusunu cevaplar.
  Şekil kontrolü ve sınıflandırmadan sonraki uçtan uca başarı değildir.

## 2. JSON alanları ne anlama geliyor?

| Alan | Anlamı |
|---|---|
| `color_masks.*.h_ranges` | Kabul edilen renk tonu (H) aralıkları. OpenCV'de H 0–179 arasıdır. |
| `color_masks.*.s_min` | En düşük doygunluk (S). Altındaki pikseller grimsi sayılır, alınmaz. |
| `color_masks.*.v_min` | En düşük parlaklık (V). Altındaki pikseller fazla karanlık sayılır, alınmaz. |
| `color_masks.*.classes` | Bu maskenin aday ürettiği sınıflar. |
| `morphology.enabled` | Maskeye açma/kapama uygulanıp uygulanmayacağı. Şu an `false`. |
| `hiz_30_candidates.methods` | 30 levhası için birlikte kullanılan aday yöntemleri. Adaylar birleştirilir. |
| `hiz_30_candidates.edge` | Gri görüntü, Gauss bulanıklaştırma, Canny, kapama, kontur kutuları. |
| `hiz_30_candidates.mser` | Gri görüntüde MSER bölgeleri (`delta`, en küçük ve en büyük alan, piksel). |
| `hiz_30_candidates.gray_mask` | Düşük doygunluklu ve parlak pikseller (levhanın beyaz-gri zemini). |

## 3. Kırmızı maske (Dur, Yol Ver, Kasis)

**Seçilen:** H 0–9 veya 170–179, S ≥ 40, V ≥ 80

**Neden iki H aralığı?** Kırmızı, HSV renk çemberinde 0'ın iki yanında durur
(0'ın hemen üstü ve 179'un hemen altı). Tek aralık kırmızının yarısını kaçırır.

**S ve V (H sabit):**

| S | V | Bulunabilir |
|---|---|---|
| 30 | 80 | %90,5 |
| **40** | **80** | **%91,3** |
| 50 | 80 | %90,7 |
| 60 | 80 | %88,1 |
| 40 | 40 | %74,9 |
| 40 | 120 | %72,3 |

Kaynak: `python experiments/scripts/measure_image_processing.py red_sv` (S 30–60 × V 40–120 tablosunun tamamı)

- **Belirleyici olan V.** V düşük olunca (40) levha, çevresindeki koyu kırmızımsı bölgelerle
  (gölge, kahverengi zemin) birleşip tek büyük leke olur ve kutusu levhayı tutmaz.
  V yüksek olunca (120) Yol Ver levhaları kaybolur (büyük Yol Ver levhalarının sadece %37'si
  bulunuyor), çünkü kırmızıları daha koyudur.
  Kasis daha yüksek, Yol Ver daha düşük bir V istiyor. Tek bir kırmızı maskede ortak nokta 80.
- **S'nin etkisi küçük.** 30, 40 ve 50 arasındaki fark 1 puandan az. En yüksek sonuç 40'ta.
  60'ta küçük levhalar kaybolmaya başlıyor.

**H sınırları (S ≥ 40, V ≥ 80):**

| H aralığı | Bulunabilir | Birleşme / kayıp |
|---|---|---|
| ≤ 6 veya ≥ 165 | %91,6 | 36 / 36 |
| ≤ 6 veya ≥ 170 | %91,5 | 36 / 37 |
| ≤ 9 veya ≥ 165 | %91,4 | 54 / 20 |
| **≤ 9 veya ≥ 170** | **%91,3** | **54 / 21** |
| ≤ 12 veya ≥ 170 | %87,0 | 95 / 17 |
| ≤ 9 veya ≥ 174 | %84,1 | 55 / 82 |

Kaynak: `python experiments/scripts/measure_image_processing.py red_h`

İlk dört seçenek arasındaki fark 0,3 puan, yani anlamlı değil. ≤ 9 seçildi, çünkü küçük (uzak)
Dur levhalarında daha iyi (≤ 9'da %89, ≤ 6'da %85) ve daha az levha kaybediyor (21'e karşı 37).
Sınırı 12'ye açmak kırmızıya yakın turuncu tonları da maskeye alıyor ve levhalar
çevreleriyle daha çok birleşiyor (birleşme 54'ten 95'e). Üst sınırı 174'e daraltmak ise Yol Ver ve Kasis
levhalarını kaybettiriyor (kayıp 21'den 82'ye).

## 4. Mavi maske (Yaya geçidi)

**Seçilen:** H 100–129, S ≥ 40, V ≥ 80

**Önemli bulgu:** Yaya geçidi levhasının mavisi, ortadaki beyaz üçgen yüzünden **3 parçaya
bölünür** (sol, sağ, alt bant). Tek bir parçanın kutusu levhayı neredeyse hiç tutmaz (%2).
Bu yüzden parçaların gruplanması gerekir. Bu adım koda sonra eklenecek. S eşiği iki şekilde ölçüldü:

| S | Etiketle birleştirme (üst sınır) | Etiketsiz gruplama (gerçekçi) |
|---|---|---|
| 30 | %86,9 | %52,9 |
| **40** | **%84,3** | **%68,6** |
| 50 | %79,1 | %59,2 |
| 60 | %71,7 | %49,7 |
| 80 | %56,5 | %32,5 |

(V ≥ 80 ile.) Kaynak: `python experiments/scripts/measure_image_processing.py blue`

- **Etiketle birleştirme:** Etiket kutusuna değen parçalar birleştirildi. Tespit bunu yapamaz,
  sadece "gruplama kusursuz olsaydı" sınırını gösterir.
- **Etiketsiz gruplama:** Etikete bakmadan, birbirine yakın mavi parçalar birleştirildi.
  Tespitin gerçekte yapacağı şey bu.
- **S ≥ 40 seçildi**, çünkü gerçekçi yöntemde açık farkla en iyi. S 30'da düşük doygunluklu
  mavi (örnek karelerde gözle bakıldığında gökyüzü) levha parçalarıyla gruplanıp kutuyu bozuyor.
- **V:** Mavide V'nin etkisi çok küçük. Kırmızıyla aynı değer (80) kullanıldı.
- **H:** 100–124 %82,2 · 100–129 %84,3 · 100–135 %84,3 (aynı komut). 129'dan genişletmek bir şey kazandırmıyor.
- İki yöntem arasındaki ~16 puanlık fark, maviyi iyileştirmek için en büyük fırsat.
  Gruplama yöntemi geliştirilince S yeniden değerlendirilebilir.

## 5. Morfoloji: kullanılmıyor

Kırmızı ve mavi maskeler birlikte:

| Seçenek | Bulunabilir |
|---|---|
| **yok** | **%90,0** |
| kapama 3×3 | %89,0 |
| kapama 5×5 | %87,5 |
| açma 3×3 | %85,1 |
| açma 3×3 + kapama 3×3 | %84,3 |
| açma 5×5 | %59,2 |

Kaynak: `python experiments/scripts/measure_image_processing.py morphology`

- Hiçbir seçenek sonucu iyileştirmiyor.
- Açma küçük levhaları siliyor. 3×3 açma bile küçük yaya geçitlerini %76'dan %48'e düşürüyor
  (mavi parçalar ince üçgenler olduğu için).
- JSON'daki `operation`, `kernel_size` ve `kernel_shape` alanları, `enabled: false` olduğu sürece
  etkisizdir. İleride denenirse diye denenmiş en makul değerlerle duruyorlar.

## 6. 30 levhası adayları

**Neden zor?** 30 levhasının ayırt edici bir rengi yok: beyaz zemin, siyah yazı. Gri duvar,
beton ya da açık gökyüzü önünde levhanın kenarı zayıflıyor. Tek bir yöntem yetmediği için üç
yöntem birlikte kullanılıyor. Her biri farklı levhaları yakalıyor.

**Seçilen:** üç yöntemin birleşimi (kenar + MSER + gri maske)

**Her yöntemin kendi ayarı:**

| Yöntem | Denenenler | Seçilen |
|---|---|---|
| Gri maske | S ≤ 40, V ≥ 100: %63,9 · S ≤ 30, V ≥ 120: %76,9 · **S ≤ 20, V ≥ 100: %76,9** · V ≥ 140: hepsi < %35 | S ≤ 20, V ≥ 100 (daha az aday) |
| Kenar (Canny) | blur 5, 50/150: %67,6 · blur 5, 30/90: %67,9 · **blur 3, 50/150: %70,8** | blur 3, Canny 50/150, 3×3 kapama |
| MSER | delta 8: %53,9 · **delta 5: %70,2** · delta 3: %78,7 | delta 5 (gerekçe aşağıda) |

Kaynak: `python experiments/scripts/measure_image_processing.py hiz30_gray`, `python experiments/scripts/measure_image_processing.py hiz30_edge`, `python experiments/scripts/measure_image_processing.py hiz30_mser --step 2`

- Kenar yönteminde seçilen ayar, denenen 16 seçeneğin en iyisi. Daha yüksek Canny eşikleri daha kötü sonuç verdi.
- MSER'de `min_alan` 30 ve 60 aynı sonucu verdi, 60 seçildi.
- MSER `max_alan` 50.000: OpenCV'nin varsayılanı (14.400) en büyük levhalardan küçük.

**Birleşim:**

| Seçenek | Kenar | MSER | Gri | Bulunabilir | Karede aday |
|---|---|---|---|---|---|
| ayarsız | blur 5 | delta 5 | S ≤ 40 | %89,9 | 1.223 |
| **seçilen** | **blur 3** | **delta 5** | **S ≤ 20** | **%92,7** | **1.329** |
| alternatif | blur 3 | delta 3 | S ≤ 20 | %93,8 | 2.040 |
| alternatif | blur 3 | delta 5 | S ≤ 30, V ≥ 120 | %92,7 | 1.343 |

Kaynak: `python experiments/scripts/measure_image_processing.py hiz30_union --step 2`

- MSER delta 3, +1,1 puan getiriyor ama karedeki aday sayısını %53 artırıyor.
  Sonraki aşamalar (şekil kontrolü, sınıflandırma) her adayı tek tek inceleyecek.
  Küçük bir kazanç için bu kadar fazla aday seçilmedi.
- "Karede aday": kare başına ortalama ham aday sayısı. Çoğu şekil kontrolünde elenecek.
- Gri maske ve kenar ölçümleri, ayar levhalarından 30 levhası görünen 346 karenin hepsinde yapıldı.
  MSER ve birleşim ölçümleri her oturumun her 2. karesinde (178 kare) yapıldı (`--step 2`).

**Denenip seçilmeyen:** Siyah rakamları bulup plaka kutusunu onlardan tahmin etmek.
Yakın, büyük levhalarda iyi çalışıyor, ama uzak levhalarda rakamlar birkaç piksel olduğu için
çalışmıyor.

## 7. Bilinen sınırlamalar

- **Sadece açık hava (ClearNoon) ölçüldü.** Bulutlu, ıslak, yağmurlu ve gün batımı koşulları
  ölçülmedi. Özellikle V ≥ 80, karanlık koşullarda fazla yüksek kalabilir.
- **IoU 0,5** çalışma değeri. Proje eşiği farklıysa sonuçlar değişir.
- **Şekil kuralları henüz yok.** İlk bakışta, basit köşe sayımı (`approxPolyDP`) Dur levhasında
  çalışıyor ama üçgenlerde (Yol Ver, Kasis) güvenilir değil. Şekil kuralları ölçüldükten sonra
  eklenecek. (Kaynak: `python experiments/scripts/measure_image_processing.py corners`)

## 8. Sonuçları tekrar üretmek

Gerekli: `data/raw` altında Temel set (ClearNoon b0) oturumları, `opencv-python`, `numpy`.
Komutlar repo kökünden çalıştırılır.

```
python experiments/scripts/measure_image_processing.py <bölüm>
```

Bölümler: `red_sv`, `red_h`, `blue`, `morphology`, `corners`, `hiz30_gray`, `hiz30_edge`,
`hiz30_mser --step 2`, `hiz30_union --step 2`. Ayrıntılar betiğin başındaki açıklamada.

Ayrım listesini yeniden üretmek için (`scikit-learn` gerekir):

```
python experiments/scripts/ayrim_olustur.py
```
