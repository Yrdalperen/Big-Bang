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
| `hiz_30_candidates.mser` | Gri görüntüde MSER bölgeleri (`delta`, en küçük ve en büyük alan, piksel). |
| `hiz_30_candidates.gray_mask` | Düşük doygunluklu ve parlak pikseller (levhanın beyaz-gri zemini). |
| `color_masks.blue.grouping` | Mavi parçaların gruplanması: `alpha` = birleşme payı (iki parça arasındaki boşluk, büyük olanın yüksekliğinin `alpha` katından küçükse birleşir), `min_part_area` = gruplamaya alınacak en küçük parçanın kutu alanı (piksel). Mavi tablolarındaki gerçekçi ölçüm bu değerlerle yapıldı. |
| `preprocess.clahe` | V kanalında bölgesel kontrast eşitleme. **Kapalı; değerler ölçülmedi** (OpenCV'de yaygın başlangıç değerleri). Açılırsa bütün eşikler yeniden ölçülmeli. |
| `preprocess.roi` | İlgi bölgesi: karenin sadece bu oranlar (0–1) arasındaki kısmı işlenir. **Kapalı; değerler henüz ölçülmedi** (0–1 = bütün kare). |
| `filters.min_side` | Kısa kenarı bu değerden (piksel) küçük adaylar atılır. Değerlendirme kuralıyla aynı tutuldu (bkz. "Aday filtreleri" bölümü). |
| `filters.border_tol` | Kare kenarına bu kadar piksel yakın kutular "kenara değen" sayılır ve en-boy filtresinden muaftır. |
| `filters.max_long` | Renk grubu başına: uzun kenarı bu değerden (piksel) büyük adaylar atılır. |
| `filters.aspect` | Renk grubu başına: en-boy (genişlik / yükseklik) aralığı; dışındaki adaylar atılır (kenara değenler hariç). |
| `filters.min_extent` | Renk grubu başına: doluluğu (bölge alanı / kutu alanı, ekipteki adıyla extent) bu değerden düşük adaylar atılır. `null` = uygulanmaz. |
| `filters.dedupe_iou` | Tekrarları birleştirme: aynı grupta kendinden önce gelen bir kutuyla IoU bu değere eşit ya da büyükse kutu atılır. |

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
- **Şekil kuralları henüz yok.** Basit köşe sayımı (`approxPolyDP`) Dur levhasında çalışıyor ama
  üçgenlerde (Yol Ver, Kasis) güvenilir değil. (Kaynak: `python experiments/scripts/measure_image_processing.py corners`)
- **Hız henüz kayıt altına alınmadı.** Filtre sonrası kare başına süre (ortalama ve p95) 6 sette ölçülecek;
  MSER delta 3 ve tekrar filtresinin en kalabalık karelerdeki süresi buna dahil. Karede aday sayısı ölçüldü
  (bkz. "Aday filtreleri").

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
python experiments/scripts/measure_filters.py verify
```

`verify`, JSON'daki filtreler ya da `src/image_processing/detect.py` her değiştiğinde yeniden çalıştırılır:
"AYNI" değilse tablolar artık canlı kodu anlatmıyordur.

Ayrım `experiments/configs/split_v1.json` dosyasından okunur; dosyayı üreten kod
`src/machine_learning/dataset_index.py`.
