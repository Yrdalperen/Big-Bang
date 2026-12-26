# Sınıflandırma Deneyleri

Bu doküman Big-Bang projesindeki sınıflandırma (machine learning) deneylerini toplar. Her bölüm aynı sırayı izler:
**soru → yöntem → tablo → karar**. Kod: `src/machine_learning/`. Bütün sayılar yazarın bilgisayarında, aşağıdaki "Yöntem" bölümündeki kurallarla üretildi.

## 1. Özet (kararlar)

| Konu | Karar |
|---|---|
| Özellikler | **HOG + HSV** (1796 boyut). `shape` doğruluğa anlamlı katkı vermedi, kullanılmıyor. |
| Eğitim verisi | **Tüm hava/blur koşulları birlikte.** Sadece ClearNoon'da eğitmek şiddetli yağmurda 0,961'e düşürüyor, hepsiyle 0,970. |
| Asıl sınıflandırıcı | **SVM** (`C=4`, `gamma = 0,25 / özellik sayısı`): doğruluk 0,988, yanlış alarm ~6, kare başına ~15 ms (10 aday). Hızlı alternatif: **RF, 100 ağaç** (0,977, ~3 ms). |
| KNN | Levhayı en az kaçıran (~100), ama yanlış alarmı yüksek (~70). Asıl sınıflandırıcı olarak önerilmiyor. |
| RF ağaç sayısı | **100.** 300 ağaçla aynı doğruluk, 3 kat hızlı, 3 kat küçük. |
| Ayar taraması | KNN ve RF için varsayılanlar yeterli. Tek anlamlı kazanç SVM'de gamma'yı küçültmek (+0,2 puan). |
| Sınıf 0 | "Levha değil" sınıfı eğitime ve ölçüme dahil. Yanlış alarm çok az, asıl hata levhanın kaçırılması. |

Hattaki rol dağılımı (kapı + asıl model) Alperen'in uçtan uca ölçümüne bağlıdır, bkz. Bölüm 10.

## 2. Yöntem

**Veri.** CARLA simülasyonunda (Town07, Town15) 6 koşul: ClearNoon (blur 0 ve 0,45), ClearSunset, CloudyNoon, HardRainNoon, WetNoon. Toplam 12.311 etiketli kutu, 202 fiziksel levha. Sınıflar: 0 Levha değil, 1 Dur, 2 Yol Ver, 3 30, 4 Yaya geçidi, 5 Kasis. Kısa kenarı 20 pikselden küçük kutular kullanılmıyor (hat da böyle), 15 pikselden küçük etiket zaten yok.

**Bölme ve sızıntı.** Bölme kareye değil **fiziksel levhaya (`key`)** göre yapıldı: 130 levha train, 31 val, 41 test. Aynı levhanın hiçbir karesi iki tarafta olmaz. Tek bir bölme dosyası var (`split_v1.json`). **Test parçasına hiç dokunulmadı**; test, takım tarafından en sonda bir kez ölçülecek.

**Sınıf 0 (levha değil).** Detektörün bulduğu, hiçbir etiketli levhaya değmeyen adaylardan üretildi (`src/integration/make_negatives.py`, renk gruplarından en fazla 3'er aday/kare). 9.200 örnek (train + val). Negatifler yalnızca train ve val karelerinden üretilir, bu yüzden **sınıf 0 testte ölçülemez**.

**Değerlendirme.** Train+val (16.190 kutu) üzerinde **levha-gruplu, sınıf dengeli 5 katlı çapraz doğrulama** (`StratifiedGroupKFold`). Negatiflerin grubu **rota** (`bg@<harita>_<spawn>`): aynı rotanın 6 hava varyantı aynı arka planı gösterdiği için aynı katta tutulur (arka plan sızıntısını önlemek için). Oturum bazlı gruplama ile fark küçük çıktı (Bölüm 4.2).

**Metrikler.** Doğruluk ve makro-F1'e ek olarak iki hata türü ayrı sayılır, çünkü hatta farklı sonuç doğurur:
- **Kaçırılan levha:** gerçekte levha olan, "levha değil" tahmin edilen kutu sayısı.
- **Yanlış alarm:** gerçekte "levha değil" olan, levha sanılan kutu sayısı (9.200 negatiften).

**Ayarlar.** Ölçekleme `Pipeline` içinde (sadece eğitim verisinden öğrenilir), `class_weight="balanced"`. Varsayılanlar: SVM `C=1, gamma="scale", rbf`; RF 300 ağaç; KNN `k=5, distance`.

## 3. Sınıf 0 ve boyut (A1, A3)

**Soru.** "Levha değil" sınıfı eklenince sonuç nasıl değişiyor? Küçük (20–30 px) adaylarda doğruluk ne kadar?

**İlk ölçüm** (RF, HOG+HSV, oturum gruplu, 16.190 kutu): doğruluk 0,978, makro-F1 0,976. "Levha değil": precision 0,96, recall 1,00. Hataların tamamı levha → "levha değil" yönünde (354 kutu, ~%5), yanlış alarm 2/9.200. Levhalar birbirine karışmıyor.

**Boyuta göre doğruluk (A3)**, sınıf 0 olmadan (5 sınıf), RF HOG+HSV:

| Varyant | 15–20 px | 20–25 px | 25–30 px | 30–40 px | 40+ px | Genel |
|---|---|---|---|---|---|---|
| (a) ≥20 px ile eğit, val'de ≥10 px ölç | 0,979 (673) | 0,981 (324) | 1,000 (180) | 1,000 (252) | 0,982 (660) | 0,985 |
| (b) ≥10 px ile eğit, CV | 0,992 (2561) | 0,994 (1680) | 0,999 (960) | 0,995 (1356) | 0,997 (2994) | 0,995 |

Parantez içi kutu sayısı. 10–15 px'te hiç etiket yok. **Sınıf 0 dahil** (Bölüm 4) 20–25 px grubu en zayıf kalıyor (RF 0,963, SVM 0,978, KNN 0,987).

**Karar.** Sınıflandırıcı 15–25 px adaylarda da kullanılabilir (%98–99, levha-gruplu ölçümde). Küçük kutularda hata biraz yüksek, ama bu grupta kutu sayısı ve levha sayısı az olduğu için fark kesin sayılmamalı. `--min-side` varsayılanı 20 (hatla aynı).

## 4. Algoritma karşılaştırması (B1)

### 4.1 Rota gruplu CV (asıl karşılaştırma)

HOG+HSV, 16.190 kutu, 5 kat:

| Algoritma | Doğruluk | Makro-F1 | Kaçırılan levha | Yanlış alarm |
|---|---|---|---|---|
| RF (300 ağaç) | 0,977 | 0,975 | 367 | 9 |
| SVM (varsayılan) | 0,986 | 0,984 | 217 | 6 |
| KNN (k=5) | 0,989 | 0,988 | 101 | 76 |

Koşula göre doğruluk:

| Koşul | RF | SVM | KNN |
|---|---|---|---|
| ClearNoon (blur 0) | 0,979 | 0,986 | 0,990 |
| ClearNoon (blur 0,45) | 0,980 | 0,987 | 0,988 |
| ClearSunset | 0,976 | 0,986 | 0,988 |
| CloudyNoon | 0,980 | 0,987 | 0,990 |
| HardRainNoon | 0,967 | 0,984 | 0,990 |
| WetNoon | 0,979 | 0,987 | 0,989 |

Boyuta göre doğruluk:

| Boyut | RF | SVM | KNN |
|---|---|---|---|
| 20–25 px | 0,963 | 0,978 | 0,987 |
| 25–30 px | 0,983 | 0,993 | 0,990 |
| 30–40 px | 0,986 | 0,992 | 0,992 |
| 40+ px | 0,980 | 0,986 | 0,989 |

**Yorum.**
- KNN en yüksek doğruluğu veriyor, ama bu iki hata türünün farklı ağırlığıyla yanıltıcı: levhayı az kaçırıyor, ancak negatiflerin %0,8'ini levha sanıyor (kare başına yüzlerce aday olan bir hatta yanlış alarm sayısını çarpar).
- SVM ve RF'de yanlış alarm çok az, ama levha kaçırıyorlar (SVM 217, RF 367). SVM bu dengede en iyisi.
- Güven skorlarının anlamı algoritmaya göre farklıdır (RF: ağaç oyu oranı, SVM: Platt olasılığı, KNN: k=5 için kaba oranlar), bu yüzden eşikler algoritmalar arasında doğrudan karşılaştırılamaz.

### 4.2 Sızıntı kontrolü (oturum bazlı gruplama ile fark)

Negatifleri oturum yerine rota bazlı gruplamak (arka plan sızıntısı kontrolü):

| | Doğruluk (oturum → rota) | Yanlış alarm (oturum → rota) |
|---|---|---|
| RF | 0,978 → 0,977 | 2 → 9 |
| SVM | 0,986 → 0,986 | 4 → 6 |
| KNN | 0,990 → 0,989 | 54 → 76 |

Etki küçük. En çok etkilenen, ezber yapan KNN (yanlış alarm +%41). Sıralama değişmedi.

### 4.3 Ayar taraması (grid search)

Aynı CV ile (rota gruplu, 5 kat). SVM taraması hız için olasılık (probability) kapalı çalıştırıldı; sıralama aynı kalır ama sayılar hatta kullanılan olasılıklı modelle biraz oynayabilir.

**KNN (k, ağırlık):** k=3, 5, 9 neredeyse aynı (doğruluk 0,989; kaçırılan 99–103; yanlış alarm 68–84). k=15'te yanlış alarm 55–57'ye düşüyor, kaçırılan 129–138'e çıkıyor (sadece denge değişiyor). Ağırlık türü fark yaratmıyor. **Varsayılan yeterli.**

**RF (100 ağaç):**

| max_features | Doğruluk | Kaçırılan | Yanlış alarm | Süre |
|---|---|---|---|---|
| `sqrt` (varsayılan) | 0,977 | 373 | 7 | 16 sn |
| 0,05 | 0,977 | 364 | 12 | 32 sn |
| 0,2 | 0,979 | 324 | 14 | 123 sn |

`max_depth` (30 / sınırsız) fark yaratmadı. Özellik oranını artırmak +0,2 puan ve 49 levha daha az kaçırma veriyor, ama yanlış alarm 2 katına çıkıyor ve 8 kat yavaş. **Varsayılan kalsın.**

**SVM (C, gamma = çarpan / özellik sayısı):**

| C | gamma ×0,125 | ×0,25 | ×0,5 | ×1 (varsayılan) | ×2 |
|---|---|---|---|---|---|
| 1 | 0,987 / 204 / 10 | 0,988 / 183 / 9 | 0,988 / 194 / 6 | 0,986 / 219 / 5 | 0,980 / 324 / 5 |
| 4 | 0,988 / 179 / 9 | 0,988 / 188 / 6 | 0,988 / 197 / 5 | 0,986 / 221 / 4 | 0,980 / 325 / 4 |

Hücreler: doğruluk / kaçırılan / yanlış alarm. C=0,5 ve 16 da benzer. C neredeyse etkisiz. gamma 0,125–0,5 aralığı düz bir plato (fark gürültü sınırında), gamma büyüdükçe belirgin kötüleşiyor.

**Karar.** SVM için `C=4, gamma = 0,25 / özellik sayısı` (platonun ortası): doğruluk 0,988, kaçırılan 188, yanlış alarm 6 (varsayılan: 0,986 / 219 / 5). Pratik ifadeyle `SVMClassifier(C=4, gamma=0.25/1796)`.

## 5. Koşullar arası genelleme (B2)

**Soru.** Model sadece güneşli öğlede (ClearNoon, blur 0) eğitilirse diğer koşullarda ne kadar düşer?

**Yöntem.** ClearNoon (blur 0) train kutularıyla eğit, diğer koşulların **val** kutuları ve negatifleriyle ölç (RF, HOG+HSV, sınıf 0 dahil). Karşılaştırma için "hepsinde eğit" aynı val'de ölçüldü.

| Test koşulu | ClearNoon'da eğit | Hepsinde eğit | Fark |
|---|---|---|---|
| ClearNoon (aynı koşul) | 0,977 | 0,981 | +0,4 |
| ClearNoon blur 0,45 | 0,981 | 0,981 | 0 |
| WetNoon | 0,980 | 0,980 | 0 |
| CloudyNoon | 0,977 | 0,979 | +0,2 |
| ClearSunset | 0,977 | 0,979 | +0,2 |
| **HardRainNoon** | **0,961** | **0,970** | **+0,9** |

**Yorum.** Bulanıklık, ıslak zemin, bulutlu hava ve gün batımı genelleme sorunu çıkarmıyor. Tek gerçek zayıflık şiddetli yağmur (özellikle "30" ve Kasis'in recall'u: 0,85 ve 0,89, hepsi "levha değil" yönünde hata). Val yalnızca 31 levha içerdiği ve koşul başına ~500 kutu olduğu için 0,2–0,4 puanlık farklar gürültü sayılmalı; HardRain farkı hem bu testte hem Bölüm 4'te çıktığı için ciddiye alınır.

**Karar.** Son modeli **tüm koşullarla** eğit (maliyeti yok, hiçbir koşulu kötüleştirmiyor).

## 6. Özellik ablasyonu (B3)

**Soru.** Hangi özellik gruplarına ihtiyaç var? RF, rota gruplu, 5 kat, 16.190 kutu.

| Özellikler | Boyut | Doğruluk | Makro-F1 | Kaçırılan | Yanlış alarm | Levhalar arası karışma | HardRain |
|---|---|---|---|---|---|---|---|
| HSV | 32 | 0,938 | 0,920 | 316 | 435 | 257 | 0,935 |
| HOG | 1764 | 0,975 | 0,973 | 392 | 6 | 0 | 0,966 |
| HOG + HSV | 1796 | 0,977 | 0,975 | 367 | 9 | 0 | 0,967 |
| HOG + HSV + shape | 1803 | 0,977 | 0,976 | 358 | 7 | 0 | 0,970 |

**Yorum.**
- Asıl işi **şekil bilgisi (HOG)** yapıyor. Renk onun üstüne yalnızca +0,2 puan ekliyor, `shape` ise +0,1 (gürültü sınırı). Alperen'in zamanlama ölçümüne göre `shape` ayrıca yavaş (+45 ms), kazançsız.
- **Renk tek başına yetersiz:** 435 yanlış alarm (%4,7) ve levhalar arası 257 karışma (özellikle Kasis ↔ Yol Ver: ikisi de kırmızı/sarı ağırlıklı). Gün batımında renkler kaydığı için HSV'nin en düşük olduğu koşul ClearSunset (0,922). HOG'lu modellerde böyle bir düşüş yok.
- Buna rağmen renk, hattaki **kapı** için yeterli: kapının işi levhanın hangisi olduğunu bilmek değil, "bu kesin çöp" diye ucuza elemek (Bölüm 10).

**Karar.** Asıl model için **HOG + HSV**. `shape` kullanılmıyor.

## 7. Hız ve doğruluk dengesi (B4)

### 7.1 RF ağaç sayısı

Rota gruplu CV, 16.190 kutu. Süreler `n_jobs=1` ile (hat da böyle), tek çağrıda toplu tahmin; "tek çağrı" sütunu 1 adaylık çağrının süresidir (RF'de çağrı başına sabit maliyet ağaç sayısıyla orantılı).

| Ağaç | Doğruluk | Makro-F1 | Kaçırılan | Yanlış alarm | Eğitim | Tahmin (1 çağrı) | Model |
|---|---|---|---|---|---|---|---|
| 50 | 0,976 | 0,974 | 376 | 7 | 1,4 sn | 1,6 ms | 2,5 MB |
| 100 | 0,977 | 0,975 | 373 | 7 | 4,1 sn | 3,0 ms | 4,7 MB |
| 300 | 0,977 | 0,975 | 367 | 9 | 12,2 sn | 9,0 ms | 14 MB |

**Karar.** **100 ağaç.** 300 ağaçla doğruluk aynı, ama 3 kat hızlı ve küçük. 50 ağaç da çok yakın (−0,1 puan); ancak kapıda (levhayı asla atmama gereksinimi) RF-50 bir levha kaybettirdiği için (Alperen'in ölçümü) orada önerilmiyor. RF'de `n_jobs=-1` her çağrıda iş parçacığı başlatma yükü getirir (tek adaylık çağrıda ~29 ms), hatta `n_jobs=1` kullanılmalı.

### 7.2 SVM destek vektörleri

Tam veriyle eğitilen SVM (varsayılan ayar): **2117 destek vektörü / 16.190 örnek (%13,1)**. Sınıf başına: Levha değil 1537, Dur 111, Yol Ver 177, 30: 98, Yaya geçidi 83, Kasis 111. Yani destek vektörlerinin **%73'ü "levha değil" örneklerinden**: SVM'in zorlandığı yer levha / levha-değil sınırı. Tahmin süresi destek vektörü sayısıyla doğrusal artar (1,53 ms/aday, sabit çağrı maliyeti yok), eğitim 95 sn, model 30,6 MB.

### 7.3 Kare başına süre (hat bütçesi)

Özellik çıkarma Ada'nın yeni HOG'uyla 1,49 → **0,25 ms/aday** oldu. Kapıdan sonra asıl sınıflandırıcıya kare başına ~10 aday gidiyorsa:

| Algoritma | Tahmin / kare (10 aday) |
|---|---|
| RF-100 | ~3 ms |
| KNN | ~10–12 ms |
| SVM | ~15 ms |

Kapısız 299 aday varsayımıyla (eski ölçüm) üçü de 50 ms hedefini aşıyordu (RF 495, KNN 668, SVM 1420 ms), bu yüzden kapı zorunlu. Aday aday çağırmak (toplu yerine) RF ve KNN'de 100 kata kadar yavaşlatır: tahmin **toplu** yapılmalı. Süreler yazarın makinesinde ölçüldü; iki iş aynı anda çalışırken bazı ölçümler yapıldığı için süreler en kötü durum olarak okunmalı.

## 8. Hata analizi (özet)

- Hata türü tek yönlü: levha, "levha değil" olarak kaçıyor. Levhalar birbirine karışmıyor (HOG'lu modellerde).
- En çok kaçan sınıflar: Yaya geçidi ve Kasis (~%8, RF), Yol Ver (RF'de en çok sayıda), Dur ve "30" (~%4–5). SVM ve KNN'de kaçırma çok daha düşük.
- 20–25 px grubu ve şiddetli yağmur en zayıf alanlar.
- 25–40 px aralığında bazı ölçümlerde doğruluk 1,000'e yaklaşıyor, 40+ px'te biraz düşüyor. Büyük kutularda kısmi örtüşme/kenarda kesilme olabilir, kutu bazında incelenmedi.

## 9. Sınırlar ve yapılmayanlar

- Veri simülatörden. Gerçek dünya genellemesi test edilmedi.
- Val yalnızca 31 levha. Küçük farklar (≤0,3 puan) gürültü olabilir. Tek tohum, istatistiksel test yok.
- Sınıf 0 test parçasında ölçülemez (negatifler yalnızca train/val karelerinden).
- Grid search SVM için olasılıksız yapıldı, küçük bir ızgara ile sınırlı kaldı.
- Öğrenme eğrisi (B5) yapılmadı.
- Güven eşiği ve sınıf bazlı eşikler bu dokümanın kapsamında değil (Alperen'in PR eğrisi).
- Final test (takım tarafından, kod donduktan sonra tek seferde) henüz yapılmadı.

## 10. Hat içindeki rol (Alperen'in ölçümü, burada doğrulanmadı)

Alperen'in aktardığı hat durumu: detect kare başına ~164 aday üretiyor; önce **sadece HSV kullanan ucuz bir RF kapısı** adayların ~%95'ini eliyor (kapı "levha değil" derse aday HOG'a gitmiyor), asıl sınıflandırıcıya kare başına ~10 aday kalıyor. Toplam ~42 ms/kare (hedef 50 ms). Kapı için dört modeli denedi: RF-300 iyi, RF-50 bir levhayı kaybediyor, KNN çok iyi (az kaçırma), SVM üç levha atıyor (Platt olasılıkları kalibre değil). Bu, bu dokümandaki bulgularla uyumlu: kapı için "levhayı atmayan" model, asıl sınıflandırıcı için "yanlış alarmı az" model uygun. Hat içi nihai seçim uçtan uca ölçüme (`cascade_eval.py`, `pipeline --gate`) göre yapılmalı.

## 11. Yeniden üretme

Hepsi proje kök klasöründen, `.venv\Scripts\python.exe -m ...` ile. Negatif CSV'ler `make_negatives` çıktısıdır (`experiments\results\negatives\`), sonuç JSON'ları repoya eklenmez.

```
# Rota gruplu CV (algoritma, özellik seçilebilir)
python -m src.machine_learning.train_experiment --algo svm --features hog hsv --negatives <train.csv> <val.csv> --neg-group route

# Koşullar arası (ClearNoon'da eğit, başka koşulda val'de ölç)
python -m src.machine_learning.train_experiment --algo rf --features hog hsv --weather ClearNoon --blur 0 --eval-weather WetNoon --eval-blur 0 --negatives <train.csv> <val.csv>

# Hepsinde eğit, val'in hepsinde ölç (koşul ve boyut tabloları)
python -m src.machine_learning.train_experiment --algo rf --features hog hsv --eval-min-side 20 --negatives <train.csv> <val.csv>

# Ayar taraması, ağaç sayısı / destek vektörü, tahmin süresi
python -m src.machine_learning.grid_search --negatives <train.csv> <val.csv>
python -m src.machine_learning.speed_accuracy --negatives <train.csv> <val.csv>
python -m src.machine_learning.predict_time --candidates 10 --negatives <train.csv> <val.csv>
```
