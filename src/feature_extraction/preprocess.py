"""
Levha kırpıntılarını standart formata getirir (özellik çıkarımından önceki adım).

Farklı boyuttaki kırpıntılar (uzak levha 15x15, yakın levha 200x200 olabilir)
HOG / renk histogramı / geometrik özellikler hesaplanmadan önce aynı formata
getirilmelidir; yoksa özellik vektörlerinin boyu ve ölçeği tutmaz.

Adımlar:
  1) Kanal düzeltme: BGRA (CARLA ham karesi) -> BGR, tek kanal -> BGR
  2) Sabit boyuta ölçekleme (varsayılan 64x64)
  3) Renk uzayı: "bgr" (değişmez), "gray" (HOG için), "hsv" (renk histogramı için)
  4) Normalizasyon: değerler 0-1 arasına (float32)

Kullanım (kodda):
  from src.feature_extraction.preprocess import crop, preprocess, read_image
  frame = read_image("data/raw/.../rgb/004512.jpg")   # cv2.imread yerine (Türkçe karakterli yollar)
  roi = crop(frame, (x1, y1, x2, y2))
  gray = preprocess(roi, color_space="gray")        # (64, 64)    float32, 0-1
  hsv  = preprocess(roi, color_space="hsv")         # (64, 64, 3) float32, 0-1

Görsel kontrol (komut satırı):
  .venv\\Scripts\\python.exe -m src.feature_extraction.preprocess levha1.png levha2.png
  -> experiments/results/preprocess_check/ altına giriş/çıkış karşılaştırması yazar
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SIZE = (64, 64)                  # (genişlik, yükseklik)
COLOR_SPACES = ("bgr", "gray", "hsv")
# OpenCV'de 8 bit HSV: H 0-179, S 0-255, V 0-255 -> her kanal kendi en büyüğüne bölünür
_HSV_SCALE = np.array([179.0, 255.0, 255.0], dtype=np.float32)


def read_image(path, flags=cv2.IMREAD_UNCHANGED):
    """
    cv2.imread yerine kullanılır: Windows'ta cv2.imread, yolunda Türkçe vb. ASCII dışı
    karakter olan dosyaları (ör. C:\\Users\\ADANAZLIKESKİ\\...) açamaz ve None döner.
    Dosya önce Python ile okunur, sonra OpenCV'ye çözdürülür. Okunamazsa None döner.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path, img):
    """cv2.imwrite yerine kullanılır (ASCII dışı karakterli yollar için). Başarılıysa True."""
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if ok:
        buf.tofile(str(path))
    return ok


def crop(image, box):
    """
    Görüntüden (x1, y1, x2, y2) kutusunu keser. Kutu ekran dışına taşıyorsa kırpar.
    Döner: kırpıntı (kopya) ya da kutu geçersizse None.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy()


def _to_bgr(img):
    """Tek kanal / BGRA girişleri 3 kanallı BGR'ye çevirir."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"Desteklenmeyen görüntü şekli: {img.shape}")


def resize(img, size=DEFAULT_SIZE):
    """
    Sabit boyuta ölçekler. Küçültürken INTER_AREA (aliasing az),
    büyütürken INTER_LINEAR (uzak levhalar bulanık ama bloklu olmaz) kullanılır.
    En-boy oranı korunmaz: 30 levhası (dikey dikdörtgen) de kareye gerilir.
    Bütün kırpıntılara aynı işlem uygulandığı için sınıflandırma açısından tutarlıdır.
    """
    w, h = size
    shrinking = img.shape[1] > w or img.shape[0] > h
    interp = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def preprocess(crop_img, size=DEFAULT_SIZE, color_space="bgr", normalize=True):
    """
    Bir levha kırpıntısını standart görüntüye çevirir.

    crop_img    : uint8 görüntü (BGR, BGRA ya da gri), herhangi bir boyut
    size        : (genişlik, yükseklik), varsayılan (64, 64)
    color_space : "bgr" | "gray" | "hsv"
    normalize   : True ise float32 ve 0-1 arası; False ise uint8 kalır

    Döner: gray -> (h, w), bgr/hsv -> (h, w, 3)
    """
    if crop_img is None or crop_img.size == 0:
        raise ValueError("Boş kırpıntı")
    if color_space not in COLOR_SPACES:
        raise ValueError(f"color_space {COLOR_SPACES} içinden biri olmalı, gelen: {color_space!r}")
    if crop_img.dtype != np.uint8:
        raise ValueError(f"uint8 görüntü bekleniyor, gelen: {crop_img.dtype}")

    img = resize(_to_bgr(crop_img), size)

    if color_space == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif color_space == "hsv":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    if not normalize:
        return img
    if color_space == "hsv":
        return img.astype(np.float32) / _HSV_SCALE
    return img.astype(np.float32) / 255.0


def to_uint8(img, color_space="bgr"):
    """Normalize edilmiş çıktıyı tekrar görüntülenebilir uint8 BGR'ye çevirir (kontrol için)."""
    if img.dtype != np.uint8:
        scale = _HSV_SCALE if color_space == "hsv" else 255.0
        img = np.clip(np.rint(img * scale), 0, 255).astype(np.uint8)
    if color_space == "gray":
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if color_space == "hsv":
        return cv2.cvtColor(img, cv2.COLOR_HSV2BGR)
    return img


def _comparison(original, size, view=192):
    """Giriş + bgr/gray/hsv çıktıları yan yana tek bir görsel."""
    tiles = []
    orig = _to_bgr(original)
    s = view / max(orig.shape[:2])
    orig_view = cv2.resize(orig, (max(1, int(orig.shape[1] * s)), max(1, int(orig.shape[0] * s))),
                           interpolation=cv2.INTER_NEAREST)
    canvas = np.full((view, view, 3), 40, np.uint8)
    canvas[:orig_view.shape[0], :orig_view.shape[1]] = orig_view
    tiles.append((canvas, f"giris {orig.shape[1]}x{orig.shape[0]}"))
    for cs in COLOR_SPACES:
        out = to_uint8(preprocess(original, size, cs), cs)
        tiles.append((cv2.resize(out, (view, view), interpolation=cv2.INTER_NEAREST),
                      f"{cs} {size[0]}x{size[1]}"))
    labeled = []
    for img, text in tiles:
        bar = np.full((24, view, 3), 255, np.uint8)
        cv2.putText(bar, text, (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        labeled.append(np.vstack([bar, img]))
    return np.hstack(labeled)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Levha kırpıntısı ön işleme - görsel kontrol")
    parser.add_argument("images", nargs="+", help="Kırpıntı görüntü dosyaları")
    parser.add_argument("--size", type=int, nargs=2, default=list(DEFAULT_SIZE),
                        metavar=("W", "H"), help="Hedef boyut (varsayılan 64 64)")
    parser.add_argument("--out", default="experiments/results/preprocess_check")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = tuple(args.size)
    for path in args.images:
        img = read_image(path)
        if img is None:
            print(f"Okunamadı: {path}")
            continue
        for cs in COLOR_SPACES:
            out = preprocess(img, size, cs)
            print(f"{Path(path).name}: giriş {img.shape} -> {cs} {out.shape} {out.dtype} "
                  f"[{out.min():.2f}, {out.max():.2f}]")
        target = out_dir / f"{Path(path).stem}_check.png"
        write_image(target, _comparison(img, size))
        print(f"  -> {target}")


if __name__ == "__main__":
    main()
