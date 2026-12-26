"""
HSV renk histogramı özelliği.

Levhanın "ne renk" olduğunu sayılara çevirir:
  kırmızı -> dur, yol_ver, kasis      mavi -> yaya_gecidi      beyaz/gri -> hiz_30

Nasıl?
  1) Kesit preprocess ile 64x64 HSV'ye getirilir (uint8: H 0-179, S 0-255, V 0-255).
  2) Her kanal için ayrı histogram: H 16 kutu, S 8 kutu, V 8 kutu -> 32 sayı.
  3) Her histogram kendi toplamına bölünür (toplamı 1): kesit büyük de olsa küçük de
     olsa aynı ölçekte, yani "piksellerin yüzde kaçı bu renk aralığında".

Bilinmesi gerekenler:
  - Kırmızı H çemberinin iki ucundadır (0'a yakın ve 179'a yakın). Histogramda sorun değil:
    ilk ve son H kutusu ikisi de "kırmızı" bilgisini taşır.
  - Beyaz/gri piksellerde (S düşük) H anlamsızdır. hiz_30'u S ve V histogramları tanır.
  - Kutu sayıları aşağıda sabit; ileride sadece train + val ile denenip değiştirilebilir.

Kullanım (kodda):
  from src.feature_extraction.color import extract_hsv, HSV_LENGTH
  vec = extract_hsv(crop)          # (32,) float32, crop: herhangi boyutta BGR/BGRA/gri kesit

Kontrol (komut satırı, proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.feature_extraction.color levha1.png levha2.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.feature_extraction.preprocess import preprocess, read_image

HSV_SIZE = (64, 64)
HSV_BINS = (16, 8, 8)                       # (H, S, V) kutu sayısı
_RANGES = ((0, 180), (0, 256), (0, 256))   # OpenCV 8 bit HSV aralıkları (üst sınır hariç)
HSV_LENGTH = sum(HSV_BINS)                 # 32


def extract_hsv(crop_img):
    """
    Bir levha kesitinden HSV renk histogramı çıkarır.

    crop_img : uint8 BGR / BGRA / gri görüntü, herhangi bir boyut
    Döner    : (32,) float32 = [H(16) | S(8) | V(8)], her parçanın toplamı 1
    """
    hsv = preprocess(crop_img, size=HSV_SIZE, color_space="hsv", normalize=False)
    parts = []
    for ch, (bins, rng) in enumerate(zip(HSV_BINS, _RANGES)):
        h = cv2.calcHist([hsv], [ch], None, [bins], list(rng)).ravel()
        parts.append(h / max(h.sum(), 1.0))  # 64x64 = 4096 piksel, toplam asla 0 olmaz
    return np.concatenate(parts).astype(np.float32)


def describe(vec):
    """Bir vektörün okunabilir özeti: en yoğun H aralığı, ortalama S ve V seviyesi."""
    nh, ns, nv = HSV_BINS
    h, s, v = vec[:nh], vec[nh:nh + ns], vec[nh + ns:]
    k = int(np.argmax(h))
    w = 180 / nh
    s_mean = float((s * (np.arange(ns) + 0.5) * 256 / ns).sum())
    v_mean = float((v * (np.arange(nv) + 0.5) * 256 / nv).sum())
    return (f"en yoğun H: {k * w:.0f}-{(k + 1) * w:.0f} (%{h[k] * 100:.0f}), "
            f"ort. S ~{s_mean:.0f}, ort. V ~{v_mean:.0f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="HSV renk histogramı - kontrol")
    parser.add_argument("images", nargs="+", help="Levha kesiti görüntü dosyaları")
    args = parser.parse_args(argv)
    print(f"HSV: {HSV_SIZE[0]}x{HSV_SIZE[1]}, kutular H/S/V = {HSV_BINS} -> {HSV_LENGTH} boyut")
    for path in args.images:
        img = read_image(path)
        if img is None:
            print(f"Okunamadı: {path}")
            continue
        vec = extract_hsv(img)
        print(f"{Path(path).name}: {vec.shape} -> {describe(vec)}")


if __name__ == "__main__":
    main()
