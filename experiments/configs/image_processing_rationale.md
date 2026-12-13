# Görüntü işleme: tespit parametrelerinin gerekçeleri

Bu dosya, `image_processing.json` içindeki değerlerin **neden** seçildiğini anlatır.
JSON'daki bir değer değişirse bu dosya da aynı commit'te güncellenir.

## 1. Nasıl ölçüldü?

**Veri:** Temel set (ClearNoon, blur yok `b0`): 47 oturum, 4.700 kare, 202 levha. Tartışmalı kararlar
ayrıca 5 sette daha ölçüldü (Blur, Bulutlu, Islak, Yağmur, Gün batımı; bkz. "Hava koşullarında karşılaştırma" bölümü).

**Ayrım:** Ekibin ortak ayrımı kullanıldı: `experiments/configs/split_v1.json`
(üreten: `src/machine_learning/dataset_index.py`). Ayrım levhanın `key`'ine göredir
(`docs/Dataset_Kullanim.md` kural 1): bir levhanın bütün kareleri aynı tarafta kalır.

- **Ayar levhaları = train + val** (161 levha). Eşikler bunlarla seçildi.
- **Test levhaları** (41 levha) sadece en sonda, bir kez, hiçbir ayar değiştirilmeden ölçülecek.

| Sınıf | Ayar (train + val) | Test |
|---|---|---|
| dur | 17 | 4 |
| hiz_30 | 52 | 13 |
| kasis | 25 | 7 |
| yaya_gecidi | 31 | 8 |
| yol_ver | 36 | 9 |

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
| `hiz_30_candidates.mser` | Gri görüntüde MSER bölgeleri (`delta`, en küçük ve en büyük alan, tam boyut pikseli). `scale`: MSER'in çalıştığı görüntü boyutu (1 = tam, 0,5 = yarım; kutular tam boyuta geri taşınır). `full_band`: karma MSER; açıkken ufuk bandında (`y_min`–`y_max`, tam karenin y'si, `frame_size` kamerası için) ayrıca tam boyutta MSER çalışır; merkezi bantta ve uzun kenarı ≤ `max_long` olan kutular tam boyuttan, diğerleri `scale` boyutundan alınır; şerit bant ± `margin` satırdır (bkz. "MSER: karma boyut"). |
| `hiz_30_candidates.gray_mask` | Düşük doygunluklu ve parlak pikseller (levhanın beyaz-gri zemini). |
| `color_masks.blue.grouping` | Mavi parçaların gruplanması: `alpha` = birleşme payı (iki parça arasındaki boşluk, büyük olanın yüksekliğinin `alpha` katından küçükse birleşir), `min_part_area` = gruplamaya alınacak en küçük parçanın kutu alanı (piksel). Mavi tablolarındaki gerçekçi ölçüm bu değerlerle yapıldı. |
| `preprocess.clahe` | V kanalında bölgesel kontrast eşitleme. **Kapalı; değerler ölçülmedi** (OpenCV'de yaygın başlangıç değerleri). Açılırsa bütün eşikler yeniden ölçülmeli. |
| `preprocess.roi` | İlgi bölgesi (gökyüzü kırpma): karenin sadece bu oranlar (0–1) arasındaki kısmı işlenir, kutular sonra tam karenin koordinatına taşınır. **Açık:** üstten `y_min` = 0,216667 (1280×720 karede 156 satır) kesilir; yanlar ve alt kırpılmaz (bkz. "Gökyüzü kırpma"). `enabled: false` kırpmayı kapatır. |
| `parallel` | `true` ise aday üreten beş iş (kırmızı, mavi, kenar, MSER, gri) iş parçacıklarıyla aynı anda çalışır; sonuçlar her zaman aynı sırayla birleşir, adaylar seri çalışmayla birebir aynıdır. `false` = seri (bkz. "Paralel aday üretimi"). |
| `filters.min_side` | Kısa kenarı bu değerden (piksel) küçük adaylar atılır. Değerlendirme kuralıyla aynı tutuldu (bkz. "Aday filtreleri" bölümü). |
| `filters.border_tol` | Kare kenarına bu kadar piksel yakın kutular "kenara değen" sayılır ve en-boy filtresinden muaftır. |
| `filters.max_long` | Renk grubu başına: uzun kenarı bu değerden (piksel) büyük adaylar atılır. |
| `filters.aspect` | Renk grubu başına: en-boy (genişlik / yükseklik) aralığı; dışındaki adaylar atılır (kenara değenler hariç). |
| `filters.min_extent` | Renk grubu başına: doluluğu (bölge alanı / kutu alanı, ekipteki adıyla extent) bu değerden düşük adaylar atılır. `null` = uygulanmaz. |
| `filters.dedupe_iou` | Tekrarları birleştirme: aynı grupta kendinden önce gelen bir kutuyla IoU bu değere eşit ya da büyükse kutu atılır. |
| `filters.cross_group_dedupe` | `true` ise tekrar kuralı gruplar arasında da uygulanır (kırmızı, mavi, 30 sırasıyla; önce gelen kalır). Şu an `false`: denendi, faydası yok (bkz. "Konum filtresi"). |
| `filters.position` | Konum filtresi, bütün gruplar için tek. `band`: kutu merkezinin y aralığı (piksel). Oran = uzun kenar / (\|y − `horizon_y`\| + `c`) en az `min_ratio` olmalı. `horizon_y`: ufuk; kamera eğimi 0 olduğu için kare yüksekliğinin yarısı. `frame_size`: eşiklerin ölçüldüğü kare boyutu; başka boyutta kare gelirse `detect()` hata verir. `enabled: false` filtreyi kapatır. |

## 3. Kırmızı maske (Dur, Yol Ver, Kasis)

**Seçilen:** H 0–9 veya 170–179, S ≥ 40, V ≥ 80

**Neden iki H aralığı?** Kırmızı, HSV renk çemberinde 0'ın iki yanında durur
(0'ın hemen üstü ve 179'un hemen altı). Tek aralık kırmızının yarısını kaçırır.

**S ve V (Temel set, 974 kırmızı levha görünmesi):**

| S | V | Bulunabilir | Birleşme / kayıp |
|---|---|---|---|
| 30 | 80 | %90,3 | 83 / 11 |
| **40** | **80** | **%91,4** | **68 / 16** |
| 50 | 80 | %92,0 | 54 / 24 |
| 60 | 80 | %90,6 | 40 / 52 |
| 40 | 40 | %75,4 | 215 / 25 |
| 40 | 120 | %72,9 | 27 / 237 |

Kaynak: `python experiments/scripts/measure_image_processing.py red_sv` (S 30–60 × V 40–120 tablosunun tamamı)

- **Birleşme:** levha çevresiyle tek leke olmuş, kutusu levhadan büyük. **Kayıp:** levha maskeye
  girmemiş ya da parçalanmış.
- **Belirleyici olan V.** V düşük olunca (40) levha koyu zeminle birleşir (215 birleşme).
  V yüksek olunca (120) Yol Ver levhaları kaybolur (büyük Yol Ver'in sadece %38'i bulunur),
  çünkü kırmızıları daha koyudur. Ortak nokta 80.
- **S 40 ile 50 Temel sette çok yakın** (6 görünme fark). Karar bütün hava koşullarına göre verildi
  (bkz. "Hava koşullarında karşılaştırma" bölümü): S 50 yağmurda çöküyor.

**H sınırları (S ≥ 40, V ≥ 80, Temel set):**

| H aralığı | Bulunabilir | Birleşme / kayıp |
|---|---|---|
| ≤ 6 veya ≥ 170 | %91,5 | 51 / 32 |
| **≤ 9 veya ≥ 170** | **%91,4** | **68 / 16** |
| ≤ 12 veya ≥ 170 | %87,4 | 111 / 12 |
| ≤ 9 veya ≥ 174 | %84,3 | 67 / 86 |

Kaynak: `python experiments/scripts/measure_image_processing.py red_h`

- 6 ile 9 Temel sette 1 görünme farklı; 9 küçük (uzak) Dur'da daha iyi (%93'e karşı %88).
  Gün batımında 6 çöküyor (bkz. "Hava koşullarında karşılaştırma" bölümü).
- Alt sınırı 12'ye açmak turuncuya yakın tonları alır (birleşme 111); üst sınırı 174'e daraltmak
  levha kaybettirir (kayıp 86).

## 4. Mavi maske (Yaya geçidi)

**Seçilen:** H 100–135, S ≥ 40, V ≥ 80

**Önemli bulgu:** Yaya geçidi levhasının mavisi, ortadaki beyaz üçgen yüzünden **3 parçaya
bölünür**. Parçaların gruplanması gerekir. İki ölçüm var (Temel set, 261 görünme):

- **Etiketle birleştirme (üst sınır):** etiket kutusuna değen parçalar birleştirilir. Tespit bunu
  yapamaz; "gruplama kusursuz olsaydı" sınırını gösterir.
- **Etiketsiz gruplama (gerçekçi):** birbirine yakın mavi parçalar etikete bakmadan birleştirilir
  (iki kutu arasındaki boşluk, büyük olanın yüksekliğinin yarısından azsa). Tespitin gerçekte yapacağı bu.

| S | Üst sınır | Gerçekçi |
|---|---|---|
| 30 | %86,6 | %53,3 |
| **40** | %82,0 | **%67,8** |
| 50 | %79,3 | %56,3 |
| 60 | %69,0 | %50,2 |
| 80 | %55,9 | %36,4 |

(V ≥ 80 ile.) Kaynak: `python experiments/scripts/measure_image_processing.py blue`

- **S ≥ 40** gerçekçi yöntemde açık farkla en iyi. S 30'da düşük doygunluklu gökyüzü levha
  parçalarıyla gruplanıp kutuyu bozuyor.
- **V:** mavide etkisi çok küçük; kırmızıyla aynı değer (80).
- **H (gerçekçi gruplama):** 100–124 %67,4 · 100–129 %67,8 · **100–135 %68,2** · alt sınırı 95'e
  indirmek bir şey değiştirmiyor. 129 ile 135 Temel sette 1 görünme farklı; gün batımında 135,
  5 görünme daha az kaçırıyor ve aday sayısı aynı (bkz. "Hava koşullarında karşılaştırma" bölümü). 2. seçenek: 100–129.
- Üst sınır ile gerçekçi arasındaki ~14 puan, parça gruplamasını iyileştirerek kazanılabilecek pay.

## 5. Morfoloji: kullanılmıyor

Kırmızı ve mavi maskeler birlikte (Temel set):

| Seçenek | Bulunabilir | Küçük yaya |
|---|---|---|
| **yok** | **%89,4** | **%73** |
| kapama 3×3 | %88,6 | %72 |
| kapama 5×5 | %87,2 | %72 |
| açma 3×3 | %85,3 | %48 |
| açma 3×3 + kapama 3×3 | %84,3 | %48 |
| açma 5×5 | %61,4 | %11 |

Kaynak: `python experiments/scripts/measure_image_processing.py morphology`

- Hiçbir seçenek sonucu iyileştirmiyor. Açma küçük levhaları siliyor (mavi parçalar ince üçgenler).
- JSON'daki `operation`, `kernel_size` ve `kernel_shape` alanları, `enabled: false` olduğu sürece
  etkisizdir.

## 6. 30 levhası adayları

**Neden zor?** 30 levhasının ayırt edici bir rengi yok: beyaz zemin, siyah yazı. Üç yöntem
birlikte kullanılıyor; her biri farklı levhaları yakalıyor, bir levhayı herhangi biri bulursa yeter.

**Seçilen:** kenar (blur 3, Canny 50/150, 3×3 kapama) + MSER (delta 3) + gri maske (S ≤ 20, V ≥ 100)

**Her yöntem tek başına (Temel set):**

| Yöntem | Denenenler (bulunabilir, karede aday) | Seçilen |
|---|---|---|
| Gri maske | **S ≤ 20, V ≥ 100: %77,6 (81)** · S ≤ 30, V ≥ 120: %72,0 (97) · S ≤ 40, V ≥ 100: %59,1 (75) · V ≥ 140: hepsi < %35 | S ≤ 20, V ≥ 100 |
| Kenar | **blur 3, 50/150, kapama 3: %71,1 (548)** · blur 5, 50/150, kapama 3: %63,6 (440) · blur 5, 30/90, kapama 3: %65,5 (718) | blur 3, 50/150, kapama 3 (16 seçeneğin en iyisi) |
| MSER (her 2. kare) | delta 3: %75,5 (1.594) · delta 5: %65,8 (819) · delta 8: %51,6 (340) | delta 3 (birleşime göre) |

Kaynak: `python experiments/scripts/measure_image_processing.py hiz30_gray`, `... hiz30_edge`, `... hiz30_mser --step 2`

- MSER'de `min_area` 30 ve 60 aynı sonucu verdi, 60 seçildi. `max_area` 50.000: OpenCV'nin
  varsayılanı (14.400) en büyük levhalardan küçük.

**Birleşim (Temel set, 353 kare, 357 görünme):**

| Seçenek | Bulunan / kaçan | Bulunabilir | Karede aday |
|---|---|---|---|
| Ayarsız başlangıç (blur 5, delta 5, S ≤ 40) | | %88,2 | 1.344 |
| **Seçilen (delta 3)** | **336 / 21** | **%94,1** | **2.243** |
| 2. seçenek (delta 5) | 330 / 27 | %92,4 | 1.458 |

Kaynak: `python experiments/scripts/measure_image_processing.py hiz30_union`

- Delta 3, Temel sette 6 görünme daha az kaçırıyor; fark zor havalarda büyüyor (bkz. "Hava koşullarında karşılaştırma" bölümü).
  Bedeli karede ~%54 fazla aday. Öncelik levha kaçırmamak olduğu için delta 3 seçildi.
  Canlı sistemde hız yetmezse delta 5'e dönülecek.

**Denenip seçilmeyen:** Siyah rakamları bulup plaka kutusunu onlardan tahmin etmek. Yakın,
büyük levhalarda çalışıyor, uzak levhalarda rakamlar birkaç piksel olduğu için çalışmıyor.

## 7. Aday filtreleri

Filtreler, aday üretme aşamasından çıkan kutuları sonraki aşamaya (öznitelik ve sınıflandırma)
gitmeden önce azaltır. **Kabul kuralı: sıfır kayıp.** Bir filtre, ayar levhalarında (train + val)
6 setin hiçbirinde tek bir levha görünümünü bile kaybettirmemeli. Ana ölçüt kare bazında kaçırmamak.
İkinci seçenek (sadece hız sorunu çıkarsa): her sette en fazla %0,1 kayıp.

### min_side = 20

Kısa kenarı 20 pikselden küçük adaylar atılır.

- **Neden 20:** Değer, ekibin değerlendirme kuralıyla **aynı tutuldu**: `src/evaluation/eval_detection.py`
  ve `src/integration/pipeline.py` varsayılanı `--min-side 20` (kabaca 25–30 metre). Kısa kenarı 20 pikselden
  küçük levhalar değerlendirmede yok sayılır. **Değerlendirmedeki değer değişirse bu değer de gözden geçirilmeli.**
- **Bilinen kayıp (bilerek kabul edildi, 9 Aralık):** Bu filtre sıfır kayıp kuralına **uymuyor**. Kısa kenarı
  20–24 piksel olan küçük levhaların bir kısmını, kısa kenarı 12–19 piksel olan adaylar IoU ≥ 0,5 ile yakalıyor;
  filtre bu adayları atınca levha kaçıyor. Ekip kararıyla (öncelik uçtan uca çalışan hat) şimdilik 20'de kalındı;
  raporda bilinen sınırlama olarak yazılacak.

Kare bazında bulunan görünüm (her sette 1.165 görünüm; train + val, bütün kareler, IoU ≥ 0,5):

| Set | Filtresiz | min_side 20 | Kayıp |
|---|---|---|---|
| ClearNoon b0 | 1.133 | 1.119 | 14 |
| ClearNoon b0.45 | 1.133 | 1.118 | 15 |
| ClearSunset b0 | 1.143 | 1.128 | 15 |
| CloudyNoon b0 | 1.139 | 1.129 | 10 |
| HardRainNoon b0 | 1.125 | 1.108 | 17 |
| WetNoon b0 | 1.135 | 1.123 | 12 |
| **Toplam** | | | **83 (~%1,2)** |

Levha bazında (oturumda en az bir kez bulundu, 228 oturum-levha çifti): kayıp yalnız 2 (ClearSunset ve
CloudyNoon'da birer). Kayıpların çoğu 30 levhası adaylarında ve kırmızı üçgenlerde (Yol Ver, Kasis).

Üreten komutlar (repo kökünden; `<W>` ve `<B>` her set için):

```
python -m src.evaluation.eval_detection --detector src.image_processing.detect:detect --part trainval --weather <W> --blur <B>
python -m src.evaluation.eval_detection --detector src.image_processing.detect:detect_unfiltered --part trainval --weather <W> --blur <B>
```

**Diğer eşikler (karar için ölçüldü, 6 set):**

| min_side | Toplam kayıp | En kötü set | Karede ort. aday* |
|---|---|---|---|
| 10 | 0 | 0 | ~1.244 |
| 12 | 0 | 0 | ~1.007 |
| 14 | 3 | 1 | ~817 |
| 16 | 9 | 3 | ~676 |
| 20 | 83 | 17 | ~488 |
| filtresiz | 0 | 0 | ~3.441 |

\* Aday sayıları her setin her 25. karesinden (örneklem); Temel sette değerlendirme betiğinin sayısıyla tutarlı (664 / 659).

- **10 neden özel:** Sayılan en küçük levha 20 × 20 piksel. Kısa kenarı `s` olan bir adayın böyle bir levhayla
  IoU'su en fazla `s / 20` olabilir; `s < 10` ise IoU 0,5'e ulaşamaz. Yani 10, veriden bağımsız olarak kayıpsızdır.
- **Sonraki adım (planlandı):** 10 denenecek; sınıflandırıcının 10–19 piksellik kesitlerde ne yaptığı ve sürenin
  ne kadar arttığı ölçülecek. 2. seçenek (hız sorunu çıkarsa): 14 (her sette en fazla 1 kayıp).
- 20'den yüksek değerler kare bazında sonucu sadece düşürebilir (aday silmek yeni eşleşme eklemez).

### Boyut, en-boy, doluluk ve tekrar filtreleri (10 Aralık)

Gözle kontrolde (filtresiz adaylar çizildi) dört tür yanlış aday görüldü; her filtre birini hedefler:
dev kutular (gökyüzü, yarım kare) → boyut; ince uzun kutular (tel, direk, yol çizgisi) → en-boy;
dağınık lekeler (yaprak) → doluluk; aynı nesnede iç içe kutular (kenar, MSER ve gri maske aynı yeri
ayrı ayrı bulur) → tekrarları birleştirme.

**Nasıl ölçüldü:** `experiments/scripts/measure_filters.py`. Adaylar 6 setin bütün karelerinde bir kez
kaydedildi (min_side 20 sonrası). Kayıtla yapılan puanlama, değerlendirme betiğinin sayılarını
birebir tutturdu (1.119, 1.118, 1.128, 1.129, 1.108, 1.123 / 1.165). Filtreler `src/image_processing/detect.py`
içindedir; ölçüm betiği aynı fonksiyonları çağırır (gerçek karelerde `detect()` ile kayıt üzerindeki
hesap 84/84 karede birebir aynı; her setten 12 aralıklı + en kalabalık 2 kare; kaynak:
`measure_filters.py verify`).

**Eşik kuralı (ölçümden önce konuldu):**
- **Sıfır kayıp:** her eşik, ayar levhalarındaki (train + val) her bulunan görünümün **en yüksek IoU'lu
  adayını** korur. Tek aday seçilir, çünkü filtreler birlikte uygulanır: her filtre ayrı bir adayı
  korursa hepsi birlikte levhayı kaybettirebilir. Kayıp her zaman değerlendirmenin birebir eşleştirmesiyle sayılır.
- **Pay %20, bütün gruplarda ve ölçülerde:** eşik, verideki en uç değerin %20 dışına konur ve dışa doğru
  yuvarlanır (alt sınır aşağı, üst sınır yukarı).
- **Önce train ile seç, val'de kontrol et:** %10 pay train'den seçildiğinde 30 grubunda 3 val görünümü
  eşik dışında kaldı (val'de 234 piksellik yakın bir Yol Ver; train'de en büyük 207). Pay bütün gruplar
  için %20'ye çıkarıldı; train'den seçilen %20 paylı eşikler val'de 6 setin hiçbirinde kayıp vermedi.
  Bu karar val görüldükten sonra verildiği için val kısmen ayar verisine dönüşmüştür; el değmemiş
  kontrol test parçasında, en sonda bir kez yapılacaktır.
- **Son eşikler train + val'den**, betik tarafından hesaplanıp JSON'a yazılır (`--write-config`); elle yazılmaz.

**Gruplara özel kararlar:**
- **En-boy, kenara değen adaylara uygulanmaz:** kare kenarında kesilen levha ince bir dilim gibi görünür
  (ör. etiket 22 × 180 piksel). `border_tol` 2 piksel de denendi: daha çok levha olmayan adayı muaf
  tuttuğu için toplamda kötü çıktı (Temel sette 555 yerine 565 aday); 0 kullanılıyor.
- **30 grubunda doluluk yok:** kenar yönteminin açık konturları levhayı yakalasa bile alanı ~0 verir
  (sağanakta 30 levhası, doluluk 0,003). Yöntem bilgisi kayda eklenirse doluluk sadece MSER ve gri
  maskeye uygulanabilir.
- **Kırmızıda doluluk düşük kalır:** Yol Ver ve Kasis içi beyaz, kenarı kırmızı üçgenler; kırmızı maskede
  çerçeve gibi görünür (doluluk 0,22'ye kadar).

**Son eşikler (JSON'daki değerler):**

| Grup | Uzun kenar | En-boy | Doluluk |
|---|---|---|---|
| Kırmızı | ≤ 239 | 0,50 – 2,16 | ≥ 0,17 |
| Mavi | ≤ 113 | 0,53 – 1,79 | ≥ 0,10 |
| 30 grubu | ≤ 281 | 0,09 – 2,20 | — |

Tekrar eşiği: **0,97** (aynı grup içinde).

**Her adımın katkısı** (train + val, 6 set; karede ortalama aday, test levhası olmayan karelerde):

| Adım | Temel | Bulanık | Gün batımı | Bulutlu | Sağanak | Islak | Kayıp |
|---|---|---|---|---|---|---|---|
| Filtresiz (min_side 20) | 668 | 603 | 481 | 361 | 196 | 638 | — |
| + boyut | 637 | 571 | 459 | 338 | 180 | 607 | 0 |
| + en-boy | 561 | 495 | 417 | 290 | 152 | 534 | 0 |
| + doluluk | 561 | 494 | 417 | 290 | 152 | 534 | 0 |
| **+ tekrar 0,97** | **376** | **343** | **280** | **218** | **116** | **360** | **0** |
| + tekrar 0,95 (2. seçenek) | 326 | 295 | 244 | 197 | 104 | 313 | 2 |

Karede ortalama aday ~491'den ~282'ye iner (~%43). Kare bazında bulunan sayılar filtresizle aynıdır.

**2. seçenek (sadece hız sorunu çıkarsa):** tekrar 0,95 → ~246 aday, 6.990 görünümden 2'si kaybolur
(sağanak ve ıslakta birer; nedenleri kullanılmadan önce incelenecek).

**Bilinen durum:**
- Kalan adayların çoğu 30 grubunda (bitki lekeleri, yol yüzeyi). Bunları ayırabilecek seçenekler
  (kutu içi beyazlık oranı, ROI) hız sorunu çıkarsa denenecek.
- Tekrar filtresi kutuları ikişer karşılaştırır; en kalabalık karelerde (filtre öncesi ~2.200 aday)
  filtrelerin süresi ~20–31 ms (Linux sanal makine), sıradan karelerde birkaç ms.
- Filtreler adayları değiştirdiği için "levha değil" örnekleri (`src/integration/make_negatives.py`)
  yeniden üretilmelidir.

### Konum filtresi ve gruplar arası tekrar (11 Aralık)

**Amaç: hız.** Alperen'in ölçümünde (9700X) özellik çıkarma aday başına ~0,66 ms sürüyor. Aday sayısını
kayıpsız azaltmak hattın tamamını hızlandırır. Kabul kuralı aynı: 6 sette, train + val'de kayıp 0.

**Kural.** Uzaktaki levha ufka yakın ve küçük görünür; ufuktan uzakta görünen levha yakındır, yani büyüktür.
Ufuktan uzak ama küçük aday levha olamaz (gökyüzü, yol yüzeyi). İki koşul var:

- Kutu merkezi `band` içinde olmalı.
- Oran = uzun kenar / (|y − ufuk| + c) en az `min_ratio` olmalı.

Kamera düz bakıyor (`collect_data.py` ve `live.py`: eğim 0), bu yüzden ufuk karenin ortası: y = 360.

**Eşik yöntemi.** Diğer filtrelerle aynı: her bulunan levhanın en yüksek IoU'lu adayını koruyacak aralık,
%20 payla genişletilip dışa yuvarlanır. Bantta pay, aralığın genişliğinin %20'sidir; konumun kendi
büyüklüğü yoktur (y = 0 keyfi). Oran alt sınırı = en küçük oran / 1,2. Eşikler bugünkü filtrelerden
(a-e) geçen adaylarda ölçülür.

**Tek mi, grup başına mı?** Eşikler train'den, kontrol val'de (c = 30 ile ölçüldü):

| | Val'de kayıp | Atılan levha olmayan aday |
|---|---|---|
| Tek bant + tek oran | **0** | %44,0 |
| Grup başına | **3** (mavi) | %45,3 |

Mavi grupta train'de sadece 133 levha görünümü var; bant 332–382'ye daralıyor ve val'de 3 görünüm
kaçıyor. Val'de sadece 5 farklı yaya geçidi levhası var. Karar: **tek**.

**c seçimi.** Eşikler train levhalarından. c, levha olmayan adayları en çok atan değer olarak
**sadece val ve test levhası olmayan karelerde** seçildi; val seçime girmedi.

| c | 0 | 10 | 20 | 30 | 50 | 80 | 120 |
|---|---|---|---|---|---|---|---|
| Oran eşiği | 0,235 | 0,215 | 0,194 | 0,176 | 0,150 | 0,122 | 0,098 |
| Atılan levha olmayan aday | %46,2 | %45,9 | %45,2 | %44,5 | %43,6 | %42,6 | %41,7 |

Bant her c için 219–638.

**Yokuş duyarlılığı (benzetim, sadece train).** Kural ufkun hep y = 360'ta olduğunu varsayar. Araç
eğilince ufuk kayar. Kare içeriğinin k piksel kaydığı taklit edildi (20 px ≈ 1,8°, 40 px ≈ 3,6° eğim;
hesap: atan(k / 640)). Perspektif değişimi yok sayıldı; gerçek kontrol canlı denemede.
Seçim kuralı **ölçümden önce** yazıldı: (1) kaymalarda (±20, ±40) toplam kare kaybı en az olan;
(2) eşitse en az "oturumda en az bir kez bulundu" kaybı; (3) yine eşitse en çok atılan aday.

| c | 0 | 10 | 20 | 30 | 50 | **80** | 120 |
|---|---|---|---|---|---|---|---|
| Kare kaybı (dört kayma toplamı) | 6 | 6 | 4 | 4 | 1 | **0** | 0 |
| "Oturumda en az bir kez bulundu" kaybı | 0 | 0 | 0 | 0 | 0 | **0** | 0 |

Train'de bugünkü filtrelerle 5.340 görünüm ve 1.048 oturum-levha bulunuyor. Kayıpların hepsi +40 px
kaymada. Kaybın başladığı kayma: c = 0'da +25 px (~2,2°), c = 80'de +45 px (~4,0°). c = 0'ın 6 kaybı
aslında 2 levha (aynı kare farklı hava setlerinde); ikisi de ufkun 84–110 px altında duran küçük levha,
nedeni oran. Kurala göre seçilen: **c = 80**. Bedeli: c = 0'a göre 3,6 puan daha az atılan aday.

**Val kontrolü ve son aşama** (resmi eşleştirme, `match_boxes`):

| | 6 sette kayıp | Karede aday (ort., test levhası olmayan karelerde) |
|---|---|---|
| Bugünkü filtreler (a-e) | — | 282,2 |
| + konum, eşikler train'den, kayıp val'de | **0** | 165,1 |
| + konum, eşikler train + val'den, kayıp train + val'de | **0** | **165,1 (−%41,5)** |

Son eşikler: bant **219–638**, c = **80**, oran ≥ **0,122**, ufuk 360, kare 1280×720.

**Fiziksel tutarlılık (train + val, 161 levha).** Etiket kutusu ve mesafeden levhanın kameraya göre
yüksekliği hesaplandı (eğim 0 varsayımıyla). 3 levha, kare kenarından çıkmadan önce bandın dışına
düşebilir; hepsi son ~1 metrede. 41 levhada aynı levhanın hesaplanan yüksekliği görünümler arasında
0,5 m'den fazla değişiyor: düz yol varsayımı bu durumlarda tutmuyor. Nedeni ölçülmedi (olası: yokuşta
araç eğimi ya da farklı yükseklikteki yollar). Bant bu görünümleri zaten kapsıyor (kayıp 0).

**Gruplar arası tekrar: denendi, kapalı.** Aynı kutuyu iki grup bulduysa özellik çıkarma iki kez yapılır
(`pipeline.py` grup bilgisini kullanmıyor). Ölçüm (konumdan sonra, tekrar 0,97):

- 6 sette sadece **937 aday** atıyor (adayların %0,022'si, karede ~0,08). Kayıp 0.
- Tekrar filtresinin süresi kare başına ortalama 0,53 ms'den 0,78 ms'ye çıkıyor (ölçüm, Linux).
- Kazandırdığı süre ~0,07 ms (hesap: Alperen'in aday başına 0,66 ms ölçümünden, doğrudan ölçülmedi).

Kod duruyor, JSON'da `cross_group_dedupe: false`. Tekrar eşiği ya da gruplar değişirse yeniden ölçülebilir.

**Kayıplı seçenekler (ölçüldü, uygulanmadı;** temel = yeni JSON, 165,1 aday):

| Seçenek | Kayıp (6 set) | Karede aday |
|---|---|---|
| Tekrar 0,95 | 2 (sağanak ve ıslakta birer; set başına %0,09) | 145,0 (−%12) |
| min_side 24 | set başına 105–129 (~%10) | 125,6 |
| min_side 28 | set başına 278–286 (~%24) | 97,7 |

min_side seçenekleri kabul edilemez. Tekrar 0,95 "2. seçenek" sınırının (%0,1) içinde; hız yetmezse
konuşulacak aday odur.

**Filtre süresi.** Konum, tekrar filtresinden önce uygulandığı için tekrar filtresine giren aday azaldı.
En kalabalık karelerde (`verify`, set başına en kalabalık 2 kare) filtrelerin süresi:

| | Önce (10 Aralık) | Konumdan sonra |
|---|---|---|
| Linux sanal makine | ~20–31 ms | 1,3–5,5 ms |
| Kaan'ın bilgisayarı (Windows) | ~87–116 ms | 1,6–21,2 ms |

**Kare boyutu kontrolü.** Konum eşikleri piksel cinsinden ve 1280×720 / FOV 90 kamera için geçerli.
Kamera boyutu değişirse kural hiçbir hata vermeden levhaların çoğunu atardı. Bu yüzden JSON'a
`frame_size` yazıldı; konum açıkken başka boyutta kare gelirse `detect()` `FrameSizeError` verir.
Bugün `detect()`'i çağıran her yer (`eval_detection.py`, `pipeline.py`, `live.py`, `make_negatives.py`)
1280×720 kare veriyor.

**Testler neden değişti?** Yeni JSON ile iki test kırıldı, ikisi yanlış nedenle geçiyordu. Bu testler
320×240 ve 640×480 yapay kare kullanıyor; nesne, 1280×720 kamerada "gökyüzü" sayılan yerde kalıyor.
Kod doğru çalışıyordu; testlerin varsayımı eskimişti. Düzeltme:

- Yapay kareyle `detect()` sınayan testler `cfg_synthetic()` yardımcısını kullanır: gerçek JSON'un bir
  kopyası; bu kopyada konum filtresi, gökyüzü kırpma ve karma MSER kapalıdır (üçü de 1280×720 kameraya
  göre ayarlı, yapay karede anlamsız). Gerçek ayarda üçü de açıktır ve ayrı testlerle gerçek JSON'la
  sınanır.
- `test_output_format` artık en az bir kutu dönmesini de istiyor (boş listeyle geçmesin).
- Yeni `TestPosition`: açık eşiklerle bant, oran, c, kapalı anahtar, kare boyutu hatası, gruplar arası
  tekrar; ayrıca gerçek JSON ile 1280×720 karede uçtan uca test.

**Bilinen durum:**
- Val, c seçiminde kullanılmadı ama her kontrol aşamasında görüldü; kısmen ayar verisine dönüştü.
  El değmemiş kontrol test levhalarındadır.
- Yokuş duyarlılığı bir benzetimdir. Canlı denemede izlenecek. Canlıda araç eğimi (pitch)
  kaydedilirse ve eğimler hep ~2°'nin altındaysa c = 0 yeniden değerlendirilebilir.
- Tek/grup başına karşılaştırması, fiziksel tutarlılık ve yokuş duyarlılığı tabloları repodaki betikle
  değil, ayrı analiz betikleriyle üretildi.
- Filtreler adayları değiştirdiği için "levha değil" örnekleri (`src/integration/make_negatives.py`)
  yeniden üretilmelidir.

### Gökyüzü kırpma (ROI, 11 Aralık)

**Amaç: hız.** Konum filtresi adaylar üretildikten sonra çalışır; `detect()`'in en pahalı kısmını (MSER,
kenar bulma) kısaltmaz. Kırpma, levha olamayacak üst bölgeyi bu işlemlere hiç vermez. 9 Aralık kararı:
"ROI sadece hız sorunu çıkarsa" (50 ms hedefiyle koşul oluştu).

**Kesim çizgisi** (etiketlerden; sayılan levhalar, kısa kenar ≥ 20): alt sınırlar için
min(değer / 1,2, değer − 40 px), üst sınırlar için max(değer × 1,2, değer + 40 px), kareyle sınırlı.
40 px, konum filtresindeki yokuş payıyla aynı.

| | Etiket uçları | Kesim | İşlenen alan |
|---|---|---|---|
| A: train etiketleri | y 196,1 – 616,4; x 0 – 1279 | y 156 – 720 | %78,3 |
| B: train + val etiketleri | y 135,8 – 616,4 | y 95 – 720 | %86,8 |

Yanlar ve alt kırpılamıyor: levhalar kare kenarlarına kadar ve y 616'ya kadar iniyor.

**Val kontrolü (A).** 1.416 val görünümünden 6'sı kesimin dışında; bu 6 görünüm tek bir etiket (aynı kare,
6 hava setinde): kare kenarına değen 45×248 px Kasis kutusu, üstü y = 136. Bu etiket kırpma olmadan ve
filtreler kapalıyken de bulunamıyor (en iyi aday IoU 0,21–0,25). B bu etiketi de içerir.

**Kayıp.** A ve B için adaylar kırpılmış karelerden yeniden kaydedildi; bugünkü bütün filtrelerle (konum
dahil) train + val, 6 set, resmi eşleştirme:

| | Bulunan (6 set) | Kayıp | Karede aday |
|---|---|---|---|
| Kırpma yok | 1119 / 1118 / 1128 / 1129 / 1108 / 1123 | — | 165,1 |
| A (y 156) | aynı | **0** | 167,2 |
| B (y 95) | aynı | **0** | 165,3 |

Bulunan görünümler tek tek karşılaştırıldı: iki seçenekte de kaybolan 0, yeni bulunan 0. Kesim
çizgisinde birkaç yeni aday oluşuyor (A'da karede +2,1).

**Hız** (Kaan'ın bilgisayarı, `speed` komutu: aynı karelerde, aynı programda, seçenekler her karede
dönüşümlü; test levhası olan kareler hariç, 10 karede bir, 422 kare):

| Set | Kırpma yok ort / p95 | A ort / p95 | B ort / p95 |
|---|---|---|---|
| ClearNoon b0 | 62,7 / 85,9 ms | 52,0 / 69,1 ms (**−%17,0**) | 56,1 / 75,2 ms (−%10,5) |
| WetNoon b0 | 69,2 / 100,3 ms | 57,0 / 82,3 ms (**−%17,6**) | 61,6 / 88,0 ms (−%10,9) |

**Yokuş benzetimi (sadece train).** Görüntü 20–100 px yukarı kaydırıldı (~1,8°–8,9° eğim; hesap:
atan(k / 640)); üstü y < 320 olan train levhası içeren 97 kare × 6 set, 636 görünüm. Aynı kaydırılmış
karede kırpma yok / A / B karşılaştırıldı; kırpmanın kaybı = kırpmasız bulunup kırpınca bulunamayan.

| Kayma | 20 | 40 | 60 | 80 | 100 px |
|---|---|---|---|---|---|
| A kaybı, konum açık | 0 | 0 | 0 | 0 | 0 |
| A kaybı, konum kapalı | 0 | 0 | 0 | 0 | 0 |
| Konum kapalıyken tepesi A kesiminin üstüne çıkan, bulunan görünüm | 0 | 0 | 12 | 30 | 48 |

B'nin kaybı her durumda 0. Son satır benzetimin zor durumu gerçekten sınadığını gösterir: A bu
görünümlerin tepesini kesiyor, levha yine bulunuyor. Konum filtresi açıkken kırpmadan daha sıkıdır
(kutu merkezi ≥ 219); yokuşta asıl sınırlayan odur. Benzetimde perspektif değişimi yok.

**Karar: A.** A ve B ölçüldü; ikisi de kayıpsız ve benzetimde ~9°'ye kadar dayanıklı. A iki sette de
B'den ~%7 hızlı olduğu için seçildi. `enabled: false` ile kapanır; konum filtresinden bağımsızdır.

**Kayıtlar.** Ölçüm kaydı (`candidate_cache`) artık ROI A ile alınmış kayıttır; kırpmasız kayıt
`candidate_cache_roi_yok`, B `candidate_cache_roi_b` klasöründe. `verify` kayıttaki ROI ile JSON'daki ROI
aynı değilse durur: ROI kapatılırsa `--cache-dir experiments/results/detection/candidate_cache_roi_yok`.

**Testler.** ROI açılınca yapay 320×240 karelerle çalışan 7 test kırıldı (üstten 52 px kesiliyor,
kutular kırpılmış koordinatta). Yapay kare kullanan testler artık `cfg_synthetic()` kullanır (gerçek JSON,
konum ve ROI kapalı). Yeni `TestRoiConfig`: JSON'daki kesir 156. satıra karşılık geliyor, kesim konum
bandının üstünde; uçtan uca test gerçek JSON'la (konum + ROI açık) yapılır.

**Bilinen durum:** Kırpma adayları değiştirdiği için `make_negatives` yeniden üretilmelidir.

### Paralel aday üretimi (11 Aralık)

**Süre nereye gidiyor?** `parts` komutu, Kaan'ın bilgisayarı (28 mantıksal çekirdek), ClearNoon b0,
10 karede bir, 422 kare (test levhası olan kareler hariç), konum + ROI açık:

| Parça | Ortalama (OpenCV varsayılan iş parçacığı) |
|---|---|
| MSER | **44,7 ms** (~%64) |
| Kenar | 7,2 ms |
| Kırmızı | 5,2 ms |
| Gri | 4,1 ms |
| Mavi | 3,8 ms |
| Filtreler | 3,8 ms |
| Hazırlama (renk dönüşümü, kırpma) | 1,1 ms |

Beş aday işi birbirinin sonucunu kullanmaz; aynı anda çalışabilir. Paralel süre en uzun işten (MSER)
kısa olamaz. OpenCV işlemleri çalışırken Python kilidini (GIL) bırakır, bu yüzden iş parçacıkları
gerçekten aynı anda çalışır.

**Uygulama.** `generate_candidates()` işleri bir iş parçacığı havuzunda çalıştırır (havuz programda bir kez
kurulur). Sonuçlar gönderildiği sırayla (kırmızı, mavi, kenar, MSER, gri) toplanır: tekrar filtresi sıraya
bağlı olduğu için bu şart. Her iş parçacığının kendi MSER nesnesi var; `detect()` iki iş parçacığından aynı
anda çağrılırsa da güvenli.

**Sonuç** (Kaan'ın bilgisayarı, `speed --parallel-ab`: aynı 422 karede, aynı programda, dönüşümlü):

| | Ortalama | p95 | En kötü |
|---|---|---|---|
| Seri | 51,6 ms | 67,4 ms | 79,3 ms |
| Paralel | **40,3 ms (−%21,9)** | 53,3 ms | 60,1 ms |

Adaylar birebir aynı: `parts` denemesinde 422/422 kare; `verify` (paralel açık) 84/84, Linux ve Windows.

**OpenCV iş parçacığı sayısı (bilgi, uygulanmadı).** Aynı ölçümde OpenCV'nin kendi iş parçacığı sayısı 1'e
düşürülünce parçalar daha hızlı çıktı (seri 70,1 → 53,8 ms; MSER 44,7 → 33,9 ms). İki ayar sırayla
ölçüldüğü için karşılaştırma tam adil değil; ayrıca `cv2.setNumThreads` bütün programı (özellik çıkarma
dahil) etkiler. Bu yüzden `detect()`'e konmadı; hattı yöneten tarafta (pipeline) denenmesi önerildi.

**Bilinen durum:**
- Canlıda CARLA da aynı bilgisayarda çalışıyor; iş parçacıkları işlemciyi onunla paylaşır. İşlemci
  yarışı görülürse `parallel: false`.
- CLAHE nesnesi (`preprocess.py`) hâlâ paylaşılıyor; CLAHE kapalı ve hazırlama ana iş parçacığında
  yapıldığı için şimdilik sorun değil. CLAHE açılır ve `detect()` aynı anda çağrılırsa ele alınmalı.

### MSER: karma boyut (11 Aralık) — kayıpsız değil, bilinçli istisna

**Neden?** MSER `detect()` süresinin ~%64'ü (bkz. "Paralel aday üretimi"); paralel çalışmada toplam süre
MSER'in süresine eşit.

**Ölçülen seçenekler.** Hız: `speed --msers`, Kaan'ın bilgisayarı, aynı 422 karede, aynı programda.
Kayıp: `variant-loss`, 6 set, sayılan train/val levhası olan 6.690 karede gerçek `detect()` (seçenekle) bugünkü
kayıtla görünüm görünüm; train ve val ayrı; test sayılmadı. Kontrol (bugünkü ayar) her yerde 0/0.

| Seçenek | Hız (güneşli / ıslak) | Train kayıp (kazanç) | Val kayıp | Kare bazında train | Oturumda en az bir kez, train |
|---|---|---|---|---|---|
| Tam boyut (önceki) | — | — | — | %95,80 | 1.048 / 1.074 |
| delta 5 | −%11,5 / −%11,2 | 50 | 6 | %94,90 | −4 |
| min_area 100 | −%2,2 / −%1,9 | 0 | 0 | %95,80 | 0 |
| min_area 200 | −%4,9 / −%5,1 | 34 | 0 | %95,19 | −2 |
| 0,75 boyut | −%0 … −%19 (tutarsız) | 35 (12) | 0 | %95,39 | −3 |
| Yarım boyut | −%30 … −%47 | 70 (14) | 2 | %94,80 | −2 |
| **Karma** (bant tam, gerisi yarım) | **−%24,3 / −%37,5** | **6 (0)** | **0** | **%95,69** | **0** |

Güneşli setin hızı akşam ölçümlerinde öğleden sonrakinden ~20 ms yavaş çıktı (nedeni ölçülmedi); aynı ölçümdeki
karşılaştırmalar geçerli, kesin değerler Alperen'in bilgisayarında ölçülecek.

**Yarım boyutta ne kayboluyordu?** Train kayıplarının 65/70'ini bugün sadece tam boyut MSER buluyor; 66/72'sinin
merkezi ufkun ±20 px'i içinde (hepsi ±60 px), uzun kenar medyanı 32 px: uzaktaki küçük levhalar. Kaybın yarısı
tek bir Yol Ver levhası (138 görünümden 35'i): arkasında kırmızı park etmiş arabalar var, kırmızı maske levhayı
arabalarla birleştiriyor (IoU 0,31–0,37); levhayı yalnız tam boyut MSER beyaz iç üçgeninden buluyor.

**Karma.** MSER bütün görüntüde yarım boyutta + ufuk bandında (y 300–420 = ufuk ± 60) tam boyutta, iki ayrı
iş olarak (paralelde aynı anda). Bölüşüm: merkezi bantta ve uzun kenarı ≤ 60 px olan kutular tam boyuttan,
diğerleri yarım boyuttan (çift aday olmasın). Bant ve 60 px, yarım boyutta kaybolan **train** görünümlerinden
seçildi; val'de kayıp 0 (bağımsız kontrol).

**Kalan 6 kayıp** (hepsi 30 levhası, 2 durum; biri 5 hava setinde): gözle bakıldı, ikisi de karenin sağ
kenarında; levhanın neredeyse tamamı kadraj dışında, ~22×180 px'lik bir şerit görünüyor. Uzun kenarı 60 px'ten
büyük olduğu için yarım boyuttan alınıyor ve orada bulunamıyor. Düzgün görünen levha kaybı yok.

**Karar: karma, kayıpsız değil (bilinçli istisna).** 6 görünüm (kare bazında train −0,11 puan, set başına
0–2: %0–0,17), "oturumda en az bir kez" kaybı yok; karşılığında `detect()` −%24 … −%38. Kutu oturması
IoU 0,899 → 0,896. Geri dönüş: `full_band.enabled: false` → yarım boyut; `scale: 1` → önceki tam boyut, birebir.

**Kayıtlar.** Ölçüm kaydı (`candidate_cache`) karma ayarla yeniden alındı (`verify` 84/84); önceki (tam boyut
MSER) `candidate_cache_tam_mser`. Bugünkü JSON ile 6 sette bulunan: 1117 / 1118 / 1127 / 1128 / 1107 / 1122;
karede aday 165,9.

**Bilinen durum:**
- Trafikte levhaların yanında kırmızı araçlar daha sık olacak; kırmızı maske birleştirdiğinde levhayı MSER bulur.
  Bant dışındaki (yakın) levhalarda MSER yarım boyutta; bunun trafikteki etkisi ölçülmedi.
- Bant piksel cinsinden ve 1280×720 kamera için; başka boyutta kare gelirse `detect()` `FrameSizeError` verir.
- Sınıflandırıcıya etkisi (kutu oturmasındaki küçük değişim) ölçülmedi; uçtan uca hatta ölçülecek.

## 8. Hava koşullarında karşılaştırma

Tartışmalı seçenekler 6 sette ölçüldü. Her sette **aynı ayar levhaları** (train + val) kullanıldı;
test levhalarına bakılmadı. Sayılar **kaçan görünme** (küçük olan iyi).

**Kırmızı (her sette ~974 görünme):**

| Seçenek | Temel | Blur | Bulutlu | Islak | Yağmur | Gün batımı | **Toplam** | Karede aday (ort.) |
|---|---|---|---|---|---|---|---|---|
| **S ≥ 40, H ≤ 9** | 84 | 92 | 89 | 79 | **60** | 98 | **502** | 13,2 |
| S ≥ 50, H ≤ 9 | 78 | 86 | 79 | 77 | **91** | 96 | 507 | 10,0 |
| S ≥ 40, H ≤ 6 | 83 | 93 | 78 | 82 | 60 | **139** | 535 | 9,6 |

- **S ≥ 40:** toplamda en az kaçıran; S ≥ 50 yağmurda soluklaşan kırmızıyı kaybediyor (31 görünme).
  S ≥ 50 diğer setlerde biraz daha iyi ve ~%25 daha az aday veriyor → 2. seçenek.
- **H ≤ 9:** H ≤ 6 gün batımında çöküyor (turuncu ışık kırmızıyı turuncuya kaydırıyor).

**Mavi (her sette 261 görünme, gerçekçi gruplama):**

| Seçenek | Temel | Blur | Bulutlu | Islak | Yağmur | Gün batımı | **Toplam** |
|---|---|---|---|---|---|---|---|
| **H 100–135** | 83 | 109 | 68 | 85 | 45 | **36** | **426** |
| H 100–129 | 84 | 109 | 68 | 86 | 45 | **41** | 433 |

135 hiçbir sette daha kötü değil; gün batımında maviyi mora kayan ışıkta tutuyor. Karede aday
sayısı her sette aynı.

**30 levhası birleşimi (bulunabilir %, her sette ~357 görünme):**

| Seçenek | Temel | Blur | Bulutlu | Islak | Yağmur | Gün batımı |
|---|---|---|---|---|---|---|
| **delta 3** | %94,1 | %93,0 | %93,0 | %94,1 | %88,7 | %95,2 |
| delta 5 | %92,4 | %91,6 | %88,8 | %91,6 | %82,3 | %94,1 |
| Karede aday (delta 3 / 5) | 2.243 / 1.458 | 1.979 / 1.230 | 1.115 / 677 | 2.151 / 1.401 | 505 / 316 | 1.585 / 1.045 |

Kaynak: `python experiments/scripts/measure_image_processing.py compare_colors --set <set>` ve
`... hiz30_union --set <set>`; setler: `ClearNoon_b0`, `ClearNoon_b0.45`, `CloudyNoon_b0`,
`WetNoon_b0`, `HardRainNoon_b0`, `ClearSunset_b0`.

## 9. Bilinen sınırlamalar

- **Eşikler ayar levhalarıyla, bütün hava setlerinde seçildi.** Koşullara göre gerçek başarı
  en sonda test levhalarında ölçülecek.
- **Ön işleme yok.** Renk dengeleme (gün batımı) ya da CLAHE (karanlık) eklenirse eşikler yeniden
  ölçülmeli.
- **Trafik yok.** Veri setinde başka araç yok; kırmızı/mavi araçlardan gelecek yanlış adaylar
  ölçülmedi.
- **IoU 0,5** çalışma değeri. Proje eşiği farklıysa sonuçlar değişir.
- **Konum filtresi düz yol ve sabit kamera varsayar** (ufuk y = 360, kare 1280×720). Yokuşta ufuk kayar;
  benzetimde ~4°'ye kadar kayıp yok (bkz. "Konum filtresi"). Gökyüzü kırpma da aynı kamera için ölçüldü
  (benzetimde ~9°'ye kadar kayıp yok). Kamera değişirse ikisi de yeniden ölçülmeli.
- **Şekil kuralları henüz yok.** Basit köşe sayımı (`approxPolyDP`) Dur levhasında çalışıyor ama
  üçgenlerde (Yol Ver, Kasis) güvenilir değil. (Kaynak: `python experiments/scripts/measure_image_processing.py corners`)
- **Hız kayıtları Kaan'ın bilgisayarında** (Windows; `eval_detection`, 6 set sırayla, 10 karede bir, train+val).
  10 Aralık (filtreler a-e): `detect()` ortalama 103,6 ms / p95 151,4 ms. 11 Aralık öğlen (konum filtresi):
  58,9 / 77,8; bu kayıt 10 Aralık ile aynı koşulda alınmadı (kırpmasız ortalama bile düştü), farkın tamamı
  filtreye yazılamaz. 11 Aralık akşam (konum + gökyüzü kırpma + paralel + karma MSER): ortalama 24,9 ms /
  p95 36,6 ms, bulunan levhalar öğlenle aynı. Setlere göre ortalama 15,5 ms (HardRainNoon) ile 42,2 ms
  (ClearNoon b0) arası. ClearNoon b0'da Town15'in bazı güneşli oturumlarında `detect` 63-78 ms (üç ölçümde de
  aynı oturumlar; aday işlerinin hepsi, aynı sayıda kutu üretirken, başka setlere göre 1,4-2,4 kat yavaş).
  Sebebin sahne içeriği mi ölçüm ortamı mı olduğu ayrılmadı (`measure_filters.py job-times`).
  Alperen'in bilgisayarında (9700X, `pipeline.py`, ClearNoon b0 val, 5 karede bir, 10 Aralık): `detect`
  ortalama 54,1 ms, p95 83,2 ms. Kesin hız etkisi hedef makinede aynı oturumda önce/sonra ölçümüyle görülecek.

## 10. Sonuçları tekrar üretmek

Gerekli: `data/raw` altında Temel set (ClearNoon b0) oturumları, `opencv-python`, `numpy`.
Komutlar repo kökünden çalıştırılır.

```
python experiments/scripts/measure_image_processing.py <bölüm>
```

Bölümler: `compare_colors`, `red_sv`, `red_h`, `blue`, `morphology`, `corners`, `hiz30_gray`,
`hiz30_edge`, `hiz30_mser --step 2`, `hiz30_union`. Başka bir set için `--set <set>` eklenir. Ayrıntılar betiğin başındaki açıklamada.

Aday filtreleri (gerekli: bütün 6 set):

```
python -u experiments/scripts/measure_filters.py cache --weather <W> --blur <B>   (her set için)
python experiments/scripts/measure_filters.py labels
python experiments/scripts/measure_filters.py score
python experiments/scripts/measure_filters.py stats
python experiments/scripts/measure_filters.py filters --stage check
python experiments/scripts/measure_filters.py filters --stage final --dedupe-iou 0.97 0.95 --write-config
python experiments/scripts/measure_filters.py position --stage check
python experiments/scripts/measure_filters.py position --stage check --cs 80
python experiments/scripts/measure_filters.py position --stage final --c 80 --write-config
python experiments/scripts/measure_filters.py options
python experiments/scripts/measure_filters.py roi --stage check
python experiments/scripts/measure_filters.py roi --stage final
python -u experiments/scripts/measure_filters.py --cache-dir <klasör> cache --weather <W> --blur <B> --roi 0 1 0.216667 1
python experiments/scripts/measure_filters.py --cache-dir <klasör> current
python experiments/scripts/measure_filters.py speed --set ClearNoon_b0 --step 10 --rois A:0,1,0.216667,1 B:0,1,0.131944,1
python experiments/scripts/measure_filters.py parts --set ClearNoon_b0 --step 10
python experiments/scripts/measure_filters.py job-times --sets ClearNoon_b0 ClearNoon_b0.45 WetNoon_b0 --step 10
python experiments/scripts/measure_filters.py speed --set ClearNoon_b0 --step 10 --parallel-ab
python experiments/scripts/measure_filters.py speed --set ClearNoon_b0 --step 10 --msers d5:5,60,50000,1 a100:3,100,50000,1 a200:3,200,50000,1 yarim:3,60,50000,0.5 ucdortte:3,60,50000,0.75 karma:3,60,50000,0.5,1
python experiments/scripts/measure_filters.py variant-loss --set <set> --name <ad> --mser <delta,min_area,max_area,scale[,1=karma]>
python experiments/scripts/measure_filters.py variant-summary
python experiments/scripts/measure_filters.py verify
```
Yokuş benzetimleri ve görünüm görünüm karşılaştırma ayrı analiz betikleriyle yapıldı (repoda değil).

`verify`, JSON'daki filtreler ya da `src/image_processing/detect.py` her değiştiğinde yeniden çalıştırılır:
"AYNI" değilse tablolar artık canlı kodu anlatmıyordur.

Ayrım `experiments/configs/split_v1.json` dosyasından okunur; dosyayı üreten kod
`src/machine_learning/dataset_index.py`.
