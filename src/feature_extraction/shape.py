"""
Geometrik (şekil) özellikler: levhanın DIŞ HATTININ biçimini 7 sayıyla anlatır.

Neden gerekli?
  HOG kenar yönlerine, HSV renge bakar; ama "bu bir üçgen mi, sekizgen mi, daire mi,
  üçgenin sivri ucu yukarıda mı aşağıda mı?" sorusunu doğrudan sormaz. Özellikle
  Yol Ver (ters üçgen) ile Kasis (düz üçgen) aynı renkte olduğu için bu ayrım önemli.

Nasıl?
  1) Kesit 64x64'e getirilir (preprocess).
  2) Levha maskesi: Kaan'ın renk eşikleriyle kırmızı ∪ mavi piksel maskesi
     (experiments/configs/image_processing.json). Maske boşsa (ör. beyaz/gri 30 levhası)
     gri görüntüde Otsu eşiklemesi kullanılır.
  3) Maskedeki yeterince büyük (≥ %2) TÜM dış konturlar alınır ve hepsini saran
     DIŞBÜKEY ÖRTÜ (convex hull, "lastik bant") levhanın dış hattı kabul edilir.
     Neden tek kontur değil: Yaya levhasında beyaz üçgen mavi kareyi parçalara böler;
     en büyük parça sadece bir köşe olur. Örtü parçaları birleştirip kareyi geri verir,
     Otsu'nun tırtıklı kenarını da düzeltir.
  4) Bu dış hattan 7 özellik:
       aspect       genişlik / yükseklik (sınırlayıcı kutu)
       extent       dış hat alanı / kutu alanı        (kare ~1, daire ~0.79, üçgen ~0.5)
       solidity     renkli (maske) alan / dış hat alanı: dış hattın ne kadarı boyalı
                    (Dur ~1, sadece çerçevesi kırmızı Yol Ver/Kasis daha düşük)
       circularity  4πA / P²                            (daire 1, kare ~0.79, üçgen ~0.6)
       corners      approxPolyDP (ε = 0.04·çevre) köşe sayısı, en fazla 10
       tri_dir      ağırlık merkezinin dikey konumu, kutuya göre (0 üst, 1 alt):
                    düz üçgen ~0.67, ters üçgen ~0.33, simetrik şekiller ~0.5
       found        kontur bulundu mu (1/0)
  Kontur bulunamazsa hepsi 0 (found = 0). Hiçbir durumda NaN çıkmaz.

Kullanım:
  from src.feature_extraction.shape import extract_shape
  vec = extract_shape(kesit)          # (7,) float32
  .venv\\Scripts\\python.exe -m src.feature_extraction.shape kesit1.png kesit2.png
"""
import argparse
import math

import cv2
import numpy as np

from src.feature_extraction.preprocess import preprocess, read_image

SHAPE_SIZE = (64, 64)
SHAPE_NAMES = ("aspect", "extent", "solidity", "circularity", "corners", "tri_dir", "found")
SHAPE_LENGTH = len(SHAPE_NAMES)  # 7

# Kaan'ın renk maskeleri (experiments/configs/image_processing.json, version 1).
# Bilerek buraya KOPYALANDI: config değişirse eğitilmiş modellerin özellikleri
# sessizce değişmesin. Değiştirilecekse burada da değiştirip modeller yeniden eğitilmeli.
RED_H = ((0, 9), (170, 179))
BLUE_H = ((100, 135),)
S_MIN, V_MIN = 40, 80

APPROX_EPS = 0.04      # approxPolyDP toleransı, çevrenin oranı
MAX_CORNERS = 10
MIN_AREA = 0.02        # konturun en az 64x64'ün %2'si kadar olması (gürültüyü eler)


# Ton tablosu: _HUE_LUT[h] = 255 ise h tonu kırmızı ya da mavi. Üç ayrı inRange yerine
# tek tablo bakışı + tek S/V eşiği (aynı maske, ~2 kat hızlı).
_HUE_LUT = np.zeros(256, np.uint8)
for _lo, _hi in RED_H + BLUE_H:
    _HUE_LUT[_lo:_hi + 1] = 255
_CLOSE_KERNEL = np.ones((3, 3), np.uint8)


def _color_mask(hsv):
    """Kırmızı ∪ mavi piksel maskesi (uint8 0/255): tonu uygun VE S ≥ S_MIN VE V ≥ V_MIN."""
    hue_ok = cv2.LUT(cv2.extractChannel(hsv, 0), _HUE_LUT)
    sv_ok = cv2.inRange(hsv, (0, S_MIN, V_MIN), (255, 255, 255))
    return cv2.bitwise_and(hue_ok, sv_ok)


def _otsu_mask(bgr):
    """Renk yoksa gri Otsu. Hangi tarafın levha olduğu belli değil: kesit levhaya
    sıkı oturduğu için kenara daha AZ değen taraf levha kabul edilir."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    return m if (border > 0).mean() <= 0.5 else cv2.bitwise_not(m)


def find_contour(crop_img):
    """(64x64 BGR, dış hat (dışbükey örtü) ya da None, maske kaynağı 'renk'/'otsu',
    seçilen parçaların renkli alanı)."""
    bgr = preprocess(crop_img, size=SHAPE_SIZE, color_space="bgr", normalize=False)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask, source = _color_mask(hsv), "renk"
    min_px = MIN_AREA * SHAPE_SIZE[0] * SHAPE_SIZE[1]
    if cv2.countNonZero(mask) < min_px:
        mask, source = _otsu_mask(bgr), "otsu"
    # Küçük kopuklukları kapat (ince kırmızı çerçeve bulanıkta kesik çıkabilir)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = [c for c in contours if cv2.contourArea(c) >= min_px]
    if not parts:
        return bgr, None, source, 0.0
    hull = cv2.convexHull(parts[0] if len(parts) == 1 else np.vstack(parts))
    # Renkli alan: seçilen parçaların içindeki maske pikselleri.
    if len(parts) == len(contours):
        # Hiç parça elenmediyse her maske pikseli bir parçanın içindedir: doğrudan say
        colored = float(cv2.countNonZero(mask))
    else:
        # Küçük parçalar elendiyse: seçilenleri dolu çizip maskeyle kesiştir
        sel = np.zeros_like(mask)
        cv2.drawContours(sel, parts, -1, 255, -1)
        colored = float(cv2.countNonZero(cv2.bitwise_and(sel, mask)))
    return bgr, hull, source, colored


def shape_features(contour, colored_area=0.0):
    """Dış hattan 7 özellik (contour None ise sıfırlar)."""
    if contour is None:
        return np.zeros(SHAPE_LENGTH, np.float32)
    area = cv2.contourArea(contour)
    perim = cv2.arcLength(contour, True)
    x, y, w, h = cv2.boundingRect(contour)
    m = cv2.moments(contour)
    cy = m["m01"] / m["m00"] if m["m00"] > 0 else y + h / 2
    corners = len(cv2.approxPolyDP(contour, APPROX_EPS * perim, True))
    vec = [
        w / h,
        area / (w * h),
        min(colored_area / area, 1.0) if area > 0 else 0.0,
        min(4 * np.pi * area / perim ** 2, 1.0) if perim > 0 else 0.0,
        min(corners, MAX_CORNERS),
        (cy - y) / h,
        1.0,
    ]
    # Bölmeler sıfıra karşı korumalı; yine de NaN/sonsuz çıkarsa 0'a çevir.
    # (Önce ucuz Python kontrolü: np.nan_to_num her çağrıda ~5 µs tutuyordu.)
    if not all(map(math.isfinite, vec)):
        return np.nan_to_num(np.array(vec, np.float32))
    return np.array(vec, np.float32)


def extract_shape(crop_img):
    """Herhangi boyutta BGR / BGRA / gri kesit -> (7,) float32."""
    _, hull, _, colored = find_contour(crop_img)
    return shape_features(hull, colored)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kesitlerin şekil özelliklerini yazdır")
    parser.add_argument("images", nargs="+")
    args = parser.parse_args(argv)
    for path in args.images:
        img = read_image(path)
        if img is None:
            print(f"{path}: okunamadı")
            continue
        _, hull, source, colored = find_contour(img)
        vec = shape_features(hull, colored)
        print(path, f"[{source}]", " ".join(f"{n}={v:.2f}" for n, v in zip(SHAPE_NAMES, vec)))


if __name__ == "__main__":
    main()
