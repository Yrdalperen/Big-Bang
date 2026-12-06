# Veri Seti: Sınıflar ve Haritalar

Faz 0 (levha keşfi) sonucunda alınan kararlar. Değişiklik gerekirse önce ekiple konuşulur.

## Haritalar
- **Town15:** Ana harita. Sistem, demo ve verinin büyük kısmı buradan.
- **Town07:** Sadece Dur verisini artırmak için.

Neden bu ikisi: Diğer haritalarda Dur/Yol Ver kuralları çoğunlukla yere boyalı yazı.
Bu iki haritada her kural fiziksel bir tabela.

## Sınıflar

| ID | Sınıf | Şekil | Renk | Adet (fiziksel tabela) |
|---|---|---|---|---|
| 0 | Levha değil | – | – | Diğer tabelalar + yanlış adaylar |
| 1 | Dur | Sekizgen | Kırmızı | 26 (Town15: 7, Town07: 19) |
| 2 | Yol Ver | Ters üçgen | Kırmızı/beyaz | 55 |
| 3 | 30 | Dikey dikdörtgen | Beyaz zemin, siyah "SPEED LIMIT 30" | 100 |
| 4 | Yaya geçidi | Kare | Mavi | 78 |
| 5 | Kasis | Üçgen | Kırmızı çerçeve | 48 |

Park, Park yasak, Trafik ışığı uyarısı gibi diğer tabelalar **0 - Levha değil** sınıfına gider.

## CARLA'daki karşılıkları

| Sınıf | CARLA nesnesi | Kutu kaynağı |
|---|---|---|
| Dur | `BP_Stop*` (TrafficSigns parçası) | Plakanın kendi kutusu |
| Yol Ver | `BP_Yield*` (TrafficSigns parçası) | Plakanın kendi kutusu |
| 30 | `BP_SpeedLimit30*` (TrafficSigns parçası) | Plakanın kendi kutusu |
| Yaya geçidi | `SM_Signal_CrossWalk*` (Static, tek parça) | Kutunun üst kısmı (yükseklik = genişlik) |
| Kasis | `SM_Signal_BumpAhead*` (Static, tek parça) | Kutunun üst kısmı (yükseklik = genişlik x 0.87) |

## Eğitim / test ayrımı
Tabela bazında: bir fiziksel tabelanın bütün kareleri ya eğitimde ya testte.

## Tespit stratejisi
1. Kırmızı maske → Dur, Yol Ver, Kasis (şekille ayrılır)
2. Mavi maske → Yaya geçidi
3. Beyaz dikdörtgen → 30 (en zoru)