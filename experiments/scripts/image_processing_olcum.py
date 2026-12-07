"""experiments/configs/image_processing.json içindeki değerlerin seçildiği ölçümler.
Gerekçeler ve sonuç tabloları: experiments/configs/image_processing_gerekceler.md

Her bölüm, gerekçeler dosyasındaki bir tabloyu üretir.
Sadece AYAR levhaları ölçülür (experiments/configs/levha_ayrimi.json). Test levhalarına bakılmaz.

Ölçüt, "bulunabilir": maske ya da aday yöntemi BÜTÜN KAREYE uygulanır, çıkan bölgelerin
sınır kutuları alınır. Kutulardan biri levhanın etiket kutusuyla IoU >= 0,5 veriyorsa levha
"bulunabilir" sayılır. Etiketler sadece bu kontrolde kullanılır.

Kullanım (repo kökünden):
  python experiments/scripts/image_processing_olcum.py <bölüm> [--adim N]

Bölümler:
  kirmizi_sv      kırmızı maske, S ve V eşikleri          [isteğe bağlı: --s 30,40 ile S listesi]
  kirmizi_h       kırmızı maske, H sınırları
  mavi            mavi maske, S/V (iki birleştirme yöntemi) ve H
  morfoloji       açma/kapama seçenekleri (kırmızı + mavi)
  kose            köşe sayısı (approxPolyDP) ön bakışı
  otuz_gri        30 levhası, gri maske ayarı
  otuz_kenar      30 levhası, kenar (Canny) ayarı
  otuz_mser       30 levhası, MSER ayarı                  (gerekçelerde --adim 2)
  otuz_birlesim   30 levhası, üç yöntemin birleşimi       (gerekçelerde --adim 2)

--adim N: her oturumda her N. kareyi kullanır (varsayılan 1 = hepsi). Yavaş bölümleri kısaltmak için.

Tablolardaki sütunlar:
  büyük / küçük : levhanın kısa kenarı >= 30 piksel ise büyük, değilse küçük
  TÜMÜ          : bütün levha görünmelerinde bulunabilir oranı
  birleşme      : en iyi bölge levhadan büyük ama IoU < 0,5 (levha çevresiyle birleşmiş)
  kayıp         : en iyi bölge levhadan küçük ve IoU < 0,5 (levha parçalanmış ya da maskeye girmemiş)
  karede aday   : kare başına ortalama aday sayısı (kısa kenarı >= 8 piksel olanlar)
  Mavi ve köşe tablolarında birleşme/kayıp sütunu yoktur. Morfoloji tablosunda bu sütundaki
  yaya geçidi levhaları her zaman "kayıp" sayılır (orada parça alanına bakılmaz).

Gerekli: data/raw altında Temel set (ClearNoon b0) oturumları, opencv-python, numpy.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[2]
RAW = KOK / "data" / "raw"
AYAR = set(json.loads((KOK / "experiments" / "configs" / "levha_ayrimi.json").read_text(encoding="utf-8"))["ayar"])

KIRMIZI = ("dur", "yol_ver", "kasis")


# ---------------------------------------------------------------- ortak yardımcılar

def iou(a, b):
    """İki kutunun kesişim / birleşim oranı. Kutu: [x1, y1, x2, y2]."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    kesisim = ix * iy
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def kareler(siniflar, adim=1):
    """Temel setteki kareleri, içlerindeki istenen sınıflardan AYAR levhalarıyla birlikte verir."""
    for oturum in sorted(RAW.glob("*_ClearNoon_b0_*")):
        for etiket in sorted((oturum / "labels").glob("*.json"))[::adim]:
            levhalar = [x for x in json.loads(etiket.read_text(encoding="utf-8"))["signs"]
                        if x["name"] in siniflar and x["key"] in AYAR]
            if levhalar:
                yield cv2.imread(str(oturum / "rgb" / f"{etiket.stem}.jpg")), levhalar


def boy(kutu):
    return "kucuk" if min(kutu[2] - kutu[0], kutu[3] - kutu[1]) < 30 else "buyuk"


def bilesen_kutulari(maske):
    """Maskedeki bağlantılı bileşenlerin (8-komşuluk) sınır kutuları."""
    n, _, st, _ = cv2.connectedComponentsWithStats(maske, connectivity=8)
    return [[x, y, x + w, y + h] for x, y, w, h, _ in st[1:]]


def en_iyi(kutular, hedef):
    """En yüksek IoU'yu veren kutunun (IoU, alan) değeri."""
    en, alan = 0.0, 0
    for k in kutular:
        d = iou(k, hedef)
        if d > en:
            en, alan = d, (k[2] - k[0]) * (k[3] - k[1])
    return en, alan


def etiketle_birlestir(kutular, hedef):
    """ÜST SINIR ölçümü: etiket kutusuna değen bütün parçaları birleştirir.
    Tespit bunu yapamaz (gerçek karede etiket yok); 'gruplama kusursuz olsaydı' durumunu gösterir."""
    d = [k for k in kutular
         if min(k[2], hedef[2]) > max(k[0], hedef[0]) and min(k[3], hedef[3]) > max(k[1], hedef[1])]
    if not d:
        return 0.0
    return iou([min(k[0] for k in d), min(k[1] for k in d), max(k[2] for k in d), max(k[3] for k in d)], hedef)


def grupla(kutular, alfa):
    """ETİKETSİZ yakınlık gruplaması: iki kutu arasındaki yatay ve dikey boşluk, ikisinden büyük
    olanın yüksekliğinin alfa katından küçükse aynı gruba girer (zincirleme). Her grup bir aday."""
    n = len(kutular)
    ata = list(range(n))

    def bul(i):
        while ata[i] != i:
            ata[i] = ata[ata[i]]
            i = ata[i]
        return i

    for i in range(n):
        a = kutular[i]
        for j in range(i + 1, n):
            b = kutular[j]
            h = max(a[3] - a[1], b[3] - b[1])
            dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
            dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
            if dx <= alfa * h and dy <= alfa * h:
                ata[bul(i)] = bul(j)
    gruplar = {}
    for i in range(n):
        gruplar.setdefault(bul(i), []).append(kutular[i])
    return [[min(k[0] for k in g), min(k[1] for k in g), max(k[2] for k in g), max(k[3] for k in g)]
            for g in gruplar.values()]


def kirmizi_maske(hsv, s, v, h_alt=9, h_ust=170):
    h = hsv[..., 0]
    return (((h <= h_alt) | (h >= h_ust)) & (hsv[..., 1] >= s) & (hsv[..., 2] >= v)).astype(np.uint8)


def mavi_maske(hsv, s, v, h_alt=100, h_ust=129):
    h = hsv[..., 0]
    return ((h >= h_alt) & (h <= h_ust) & (hsv[..., 1] >= s) & (hsv[..., 2] >= v)).astype(np.uint8)


def say(sonuc, anahtar, d, alan, hedef):
    """sonuc[anahtar] = [bulunan, birleşme, kayıp, toplam]"""
    x = sonuc.setdefault(anahtar, [0, 0, 0, 0])
    x[3] += 1
    if d >= 0.5:
        x[0] += 1
    elif alan > (hedef[2] - hedef[0]) * (hedef[3] - hedef[1]):
        x[1] += 1
    else:
        x[2] += 1


def tablo(baslik, secenekler, sonuc, gruplar, birlesme_kayip=True):
    """birlesme_kayip=False: bu ayrımın anlamlı olmadığı tablolarda o sütunu yazmaz."""
    basliklar = [f"{s} {b}" for s, b in gruplar]
    print(f"=== {baslik} (sadece AYAR levhaları, bütün kare) ===")
    print(f"{'seçenek':<22}| " + " | ".join(f"{b:>13}" for b in basliklar) + " |   TÜMÜ"
          + (" | birleşme/kayıp" if birlesme_kayip else ""))
    for sec in secenekler:
        hucre, bulunan, toplam, birlesme, kayip = [], 0, 0, 0, 0
        for s, b in gruplar:
            x = sonuc.get((sec, s, b), [0, 0, 0, 0])
            hucre.append(f"{'%' + format(100 * x[0] / max(x[3], 1), '.0f'):>13}")
            bulunan += x[0]; toplam += x[3]; birlesme += x[1]; kayip += x[2]
        print(f"{str(sec):<22}| " + " | ".join(hucre) + f" | %{100 * bulunan / max(toplam, 1):5.1f}"
              + (f" | {birlesme}/{kayip}" if birlesme_kayip else ""))
    print()


# ---------------------------------------------------------------- 30 levhası aday yöntemleri

def kenar_adaylari(gri, blur, canny_alt, canny_ust, kapama):
    g = cv2.GaussianBlur(gri, (blur, blur), 0) if blur else gri
    k = cv2.Canny(g, canny_alt, canny_ust)
    if kapama:
        k = cv2.morphologyEx(k, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kapama, kapama)))
    konturlar, _ = cv2.findContours(k, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [[x, y, x + w, y + h] for x, y, w, h in map(cv2.boundingRect, konturlar)]


def gri_adaylari(hsv, s_max, v_min):
    return bilesen_kutulari(((hsv[..., 1] <= s_max) & (hsv[..., 2] >= v_min)).astype(np.uint8))


def mser_adaylari(mser, gri):
    return [[x, y, x + w, y + h] for x, y, w, h in mser.detectRegions(gri)[1]]


def aday_say(kutular):
    return sum(1 for k in kutular if min(k[2] - k[0], k[3] - k[1]) >= 8)


def otuz_ayar(bolum, adim):
    if bolum == "otuz_kenar":
        secenekler = [(b, a, u, k) for b in (3, 5) for a, u in ((30, 90), (50, 150), (80, 200), (100, 250)) for k in (0, 3)]
        bas = "blur canny_alt canny_ust kapama"
    elif bolum == "otuz_gri":
        secenekler = [(s, v) for s in (20, 30, 40, 50) for v in (80, 100, 120, 140)]
        bas = "s_max v_min"
    else:
        secenekler = [(d, mn) for d in (3, 5, 8) for mn in (30, 60)]
        bas = "delta min_alan"
        mserler = {p: cv2.MSER_create(delta=p[0], min_area=p[1], max_area=50000) for p in secenekler}
    bulunan = {p: [0, 0] for p in secenekler}
    aday = {p: 0 for p in secenekler}
    kare = 0
    for img, levhalar in kareler(("hiz_30",), adim):
        kare += 1
        gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for p in secenekler:
            if bolum == "otuz_kenar":
                kk = kenar_adaylari(gri, *p)
            elif bolum == "otuz_gri":
                kk = gri_adaylari(hsv, *p)
            else:
                kk = mser_adaylari(mserler[p], gri)
            aday[p] += aday_say(kk)
            for x in levhalar:
                bulunan[p][0] += 1
                bulunan[p][1] += any(iou(k, x["box"]) >= 0.5 for k in kk)
    print(f"=== 30 levhası - {bolum} (AYAR levhaları, {kare} kare, her {adim}. kare) ===")
    print(f"{bas:<32} | bulunabilir | karede aday")
    for p in secenekler:
        print(f"{str(p):<32} | %{100 * bulunan[p][1] / bulunan[p][0]:5.1f}      | {aday[p] / kare:8.0f}")
    print()


def otuz_birlesim(adim):
    # (kenar: blur, canny_alt, canny_ust, kapama), MSER delta, (gri: s_max, v_min)
    setler = {
        "ayarsız  : kenar(5,50,150,3) mser(d5) gri(S<=40,V>=100)": ((5, 50, 150, 3), 5, (40, 100)),
        "SEÇİLEN  : kenar(3,50,150,3) mser(d5) gri(S<=20,V>=100)": ((3, 50, 150, 3), 5, (20, 100)),
        "alternatif: kenar(3,50,150,3) mser(d3) gri(S<=20,V>=100)": ((3, 50, 150, 3), 3, (20, 100)),
        "alternatif: kenar(3,50,150,3) mser(d5) gri(S<=30,V>=120)": ((3, 50, 150, 3), 5, (30, 120)),
    }
    mser = {d: cv2.MSER_create(delta=d, min_area=60, max_area=50000) for d in (3, 5)}
    sonuc = {k: {"buyuk": [0, 0], "kucuk": [0, 0]} for k in setler}
    aday = {k: 0 for k in setler}
    kare = 0
    for img, levhalar in kareler(("hiz_30",), adim):
        kare += 1
        gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        ms = {d: mser_adaylari(mser[d], gri) for d in (3, 5)}
        for ad, (kp, md, gp) in setler.items():
            kk = kenar_adaylari(gri, *kp) + ms[md] + gri_adaylari(hsv, *gp)
            aday[ad] += aday_say(kk)
            for x in levhalar:
                b = boy(x["box"])
                sonuc[ad][b][0] += 1
                sonuc[ad][b][1] += any(iou(k, x["box"]) >= 0.5 for k in kk)
    print(f"=== 30 levhası - üç yöntemin birleşimi (AYAR levhaları, {kare} kare, her {adim}. kare) ===")
    print(f"{'ayar seti':<58}| büyük | küçük | TÜMÜ   | karede aday")
    for ad in setler:
        b, k = sonuc[ad]["buyuk"], sonuc[ad]["kucuk"]
        print(f"{ad:<58}| %{100 * b[1] / b[0]:4.0f} | %{100 * k[1] / k[0]:4.0f} | %{100 * (b[1] + k[1]) / (b[0] + k[0]):5.1f} | {aday[ad] / kare:7.0f}")
    print()


# ---------------------------------------------------------------- bölümler

GRUP_KIRMIZI = [(s, b) for s in KIRMIZI for b in ("buyuk", "kucuk")]
GRUP_YAYA = [("yaya", "buyuk"), ("yaya", "kucuk")]


def kirmizi_sv(s_listesi):
    secenekler = [(s, v) for s in s_listesi for v in (40, 60, 80, 100, 120)]
    sonuc = {}
    for img, levhalar in kareler(KIRMIZI):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for s, v in secenekler:
            kk = bilesen_kutulari(kirmizi_maske(hsv, s, v))
            for x in levhalar:
                d, alan = en_iyi(kk, x["box"])
                say(sonuc, ((s, v), x["name"], boy(x["box"])), d, alan, x["box"])
    tablo("Kırmızı maske - (S_min, V_min), H<=9 veya H>=170", secenekler, sonuc, GRUP_KIRMIZI)


def kirmizi_h():
    secenekler = [(a, b) for a in (6, 9, 12) for b in (165, 170, 174)]
    sonuc = {}
    for img, levhalar in kareler(KIRMIZI):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for a, b in secenekler:
            kk = bilesen_kutulari(kirmizi_maske(hsv, 40, 80, a, b))
            for x in levhalar:
                d, alan = en_iyi(kk, x["box"])
                say(sonuc, ((a, b), x["name"], boy(x["box"])), d, alan, x["box"])
    tablo("Kırmızı maske - (H<=a, H>=b), S>=40 V>=80", secenekler, sonuc, GRUP_KIRMIZI)


def mavi():
    secenekler = [(s, v) for s in (30, 40, 50, 60, 80) for v in (60, 80)]
    h_secenekleri = [(100, 124), (100, 129), (100, 135)]
    etiketli, etiketsiz = {}, {}
    for img, levhalar in kareler(("yaya_gecidi",)):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        for s, v in secenekler:
            kk = bilesen_kutulari(mavi_maske(hsv, s, v))
            gruplar = grupla([k for k in kk if (k[2] - k[0]) * (k[3] - k[1]) >= 6], alfa=0.5)
            for x in levhalar:
                say(etiketli, ((s, v), "yaya", boy(x["box"])), etiketle_birlestir(kk, x["box"]), 0, x["box"])
                d = max([iou(g, x["box"]) for g in gruplar] + [0])
                say(etiketsiz, ((s, v), "yaya", boy(x["box"])), d, 0, x["box"])
        for a, b in h_secenekleri:
            kk = bilesen_kutulari(mavi_maske(hsv, 40, 80, a, b))
            for x in levhalar:
                say(etiketli, ((a, b), "yaya", boy(x["box"])), etiketle_birlestir(kk, x["box"]), 0, x["box"])
    tablo("Mavi maske - (S_min, V_min), parçalar ETİKETLE birleştirilmiş (üst sınır)", secenekler, etiketli, GRUP_YAYA, birlesme_kayip=False)
    tablo("Mavi maske - (S_min, V_min), parçalar ETİKETSİZ gruplanmış (alfa=0,5)", secenekler, etiketsiz, GRUP_YAYA, birlesme_kayip=False)
    tablo("Mavi maske - (H alt, H üst), S>=40 V>=80, etiketle birleştirilmiş", h_secenekleri, etiketli, GRUP_YAYA, birlesme_kayip=False)


def morfoloji():
    elips = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    secenekler = {"yok": [], "acma3": [("acma", 3)], "kapama3": [("kapama", 3)],
                  "acma3+kapama3": [("acma", 3), ("kapama", 3)], "acma5": [("acma", 5)], "kapama5": [("kapama", 5)]}

    def uygula(m, ad):
        for islem, n in secenekler[ad]:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN if islem == "acma" else cv2.MORPH_CLOSE, elips(n))
        return m

    sonuc = {}
    for img, levhalar in kareler(KIRMIZI + ("yaya_gecidi",)):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mk, mm = kirmizi_maske(hsv, 40, 80), mavi_maske(hsv, 40, 80)
        for ad in secenekler:
            kk_k, kk_m = bilesen_kutulari(uygula(mk, ad)), bilesen_kutulari(uygula(mm, ad))
            for x in levhalar:
                if x["name"] == "yaya_gecidi":
                    say(sonuc, (ad, "yaya", boy(x["box"])), etiketle_birlestir(kk_m, x["box"]), 0, x["box"])
                else:
                    d, alan = en_iyi(kk_k, x["box"])
                    say(sonuc, (ad, "kirmizi", boy(x["box"])), d, alan, x["box"])
    tablo("Morfoloji (elips çekirdek), kırmızı + mavi", list(secenekler), sonuc,
          [("kirmizi", "buyuk"), ("kirmizi", "kucuk"), ("yaya", "buyuk"), ("yaya", "kucuk")])


def kose():
    """Kırmızı maskede en iyi lekenin dış konturu -> approxPolyDP -> köşe sayısı.
    Doğru sayılan: Dur 7-9 köşe, Yol Ver ve Kasis 3 köşe. Hücre: tüm levhalar içinde doğru oranı."""
    secenekler = {"yok": 0, "kapama3": 3, "kapama5": 5}
    sonuc = {}
    for img, levhalar in kareler(KIRMIZI):
        m0 = kirmizi_maske(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), 40, 80)
        for ad, n in secenekler.items():
            m = m0 if n == 0 else cv2.morphologyEx(m0, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
            sayi, etiket, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for x in levhalar:
                k = x["box"]
                en, idx = 0.0, -1
                for i in range(1, sayi):
                    xx, yy, ww, hh, _ = st[i]
                    d = iou([xx, yy, xx + ww, yy + hh], k)
                    if d > en:
                        en, idx = d, i
                for eps in (0.02, 0.04):
                    q = sonuc.setdefault(((ad, eps), x["name"], boy(k)), [0, 0, 0, 0])
                    q[3] += 1
                    if en >= 0.5:
                        xx, yy, ww, hh, _ = st[idx]
                        konturlar, _ = cv2.findContours((etiket[yy:yy + hh, xx:xx + ww] == idx).astype(np.uint8),
                                                        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        c = max(konturlar, key=cv2.contourArea)
                        kose_sayisi = len(cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True))
                        q[0] += (7 <= kose_sayisi <= 9) if x["name"] == "dur" else (kose_sayisi == 3)
    tablo("Köşe sayısı doğru oranı - (kapama, epsilon)", [(a, e) for e in (0.02, 0.04) for a in secenekler],
          sonuc, GRUP_KIRMIZI, birlesme_kayip=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Görüntü işleme parametre ölçümleri (sadece AYAR levhaları)")
    p.add_argument("bolum", choices=["kirmizi_sv", "kirmizi_h", "mavi", "morfoloji", "kose",
                                     "otuz_gri", "otuz_kenar", "otuz_mser", "otuz_birlesim"])
    p.add_argument("--adim", type=int, default=1, help="her N. kareyi kullan (varsayılan 1)")
    p.add_argument("--s", default="30,40,50,60", help="kirmizi_sv için S listesi, ör. 30,40")
    a = p.parse_args()
    if a.bolum == "kirmizi_sv":
        kirmizi_sv(tuple(int(q) for q in a.s.split(",")))
    elif a.bolum == "kirmizi_h":
        kirmizi_h()
    elif a.bolum == "mavi":
        mavi()
    elif a.bolum == "morfoloji":
        morfoloji()
    elif a.bolum == "kose":
        kose()
    elif a.bolum == "otuz_birlesim":
        otuz_birlesim(a.adim)
    else:
        otuz_ayar(a.bolum, a.adim)
