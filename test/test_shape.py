"""
Şekil özelliği testi.

1) Hızlandırma çıktıyı değiştirmedi: değişen iki parça (renk maskesi ve renkli alan)
   eski yöntemlerle karşılaştırılır. Eğitilmiş modeller bu vektörle eğitildi.
2) Her girişte uzunluk 7, float32, NaN yok; kontur yoksa hepsi 0.
3) Yapay şekillerde beklenen değerler (üçgen yönü, köşe sayısı).

Çalıştırma (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m test.test_shape
"""
import cv2
import numpy as np

from src.feature_extraction.preprocess import preprocess
from src.feature_extraction.shape import (BLUE_H, MIN_AREA, RED_H, SHAPE_LENGTH, SHAPE_SIZE,
                                          S_MIN, V_MIN, _CLOSE_KERNEL, _color_mask,
                                          extract_shape, find_contour)
from test.test_hog import random_crops, real_crops


# ---------------------------------------------------------------- referans (ESKİ yöntemler)
# Hızlandırmadan önceki hâlleri. DEĞİŞTİRMEYİN: testin ölçüsü bunlar.
def _ref_color_mask(hsv):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in RED_H + BLUE_H:
        mask |= cv2.inRange(hsv, (lo, S_MIN, V_MIN), (hi, 255, 255))
    return mask


def _ref_colored_area(crop):
    """Renkli alan: seçilen parçaları her zaman dolu çizip maskeyle kesiştirerek."""
    bgr = preprocess(crop, size=SHAPE_SIZE, color_space="bgr", normalize=False)
    _, hull, source, _ = find_contour(crop)
    if hull is None:
        return 0.0
    if source == "renk":
        mask = _ref_color_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    else:
        from src.feature_extraction.shape import _otsu_mask
        mask = _otsu_mask(bgr)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_px = MIN_AREA * SHAPE_SIZE[0] * SHAPE_SIZE[1]
    parts = [c for c in contours if cv2.contourArea(c) >= min_px]
    sel = np.zeros_like(mask)
    cv2.drawContours(sel, parts, -1, 255, -1)
    return float(cv2.countNonZero(cv2.bitwise_and(sel, mask)))


def _synthetic():
    """Beyaz zeminde kırmızı/mavi yapay şekiller -> beklenen (köşe, tri_dir aralığı)."""
    red, out = (30, 30, 220), {}
    def canvas():
        return np.full((80, 80, 3), 255, np.uint8)
    im = canvas(); cv2.fillPoly(im, [np.array([[40, 6], [74, 72], [6, 72]])], red)
    out["düz üçgen"] = (im, 3, (0.6, 0.7))
    im = canvas(); cv2.fillPoly(im, [np.array([[6, 8], [74, 8], [40, 74]])], red)
    out["ters üçgen"] = (im, 3, (0.3, 0.4))
    pts = [(40 + 34 * np.cos(np.pi / 8 + k * np.pi / 4), 40 + 34 * np.sin(np.pi / 8 + k * np.pi / 4))
           for k in range(8)]
    im = canvas(); cv2.fillPoly(im, [np.int32(pts)], red)
    out["sekizgen"] = (im, 8, (0.45, 0.55))
    im = canvas(); cv2.rectangle(im, (8, 8), (72, 72), (200, 90, 0), -1)
    out["mavi kare"] = (im, 4, (0.45, 0.55))
    return out


def main():
    ok = True
    crops = random_crops(100) + real_crops(100)

    # 1) Değişen parçalar eskisiyle aynı mı?
    same_mask = all(
        np.array_equal(_color_mask(h), _ref_color_mask(h))
        for h in (cv2.cvtColor(preprocess(c, size=SHAPE_SIZE, color_space="bgr", normalize=False),
                               cv2.COLOR_BGR2HSV) for c in crops))
    same_area = all(find_contour(c)[3] == _ref_colored_area(c) for c in crops)
    print(f"  renk maskesi eskisiyle aynı ({len(crops)} kesit): {same_mask}")
    print(f"  renkli alan eskisiyle aynı  ({len(crops)} kesit): {same_area}")
    ok &= same_mask and same_area

    # 2) Uzunluk / tip / NaN / boş durum
    X = np.stack([extract_shape(c) for c in crops])
    good = X.shape == (len(crops), SHAPE_LENGTH) and X.dtype == np.float32 and np.isfinite(X).all()
    empty = extract_shape(np.zeros((30, 30, 3), np.uint8))
    good &= not empty.any()
    print(f"  uzunluk 7, float32, NaN yok, boşta hepsi 0: {good}")
    ok &= good

    # 3) Yapay şekiller
    for name, (im, corners, (lo, hi)) in _synthetic().items():
        v = extract_shape(im)
        g = v[4] == corners and lo <= v[5] <= hi and v[6] == 1
        print(f"  {name:10s} köşe {int(v[4])} (beklenen {corners}), tri_dir {v[5]:.2f} "
              f"(beklenen {lo}-{hi}): {g}")
        ok &= bool(g)

    print("SONUÇ:", "GEÇTİ" if ok else "KALDI")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
