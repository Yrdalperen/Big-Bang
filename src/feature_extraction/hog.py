"""
HOG (Histogram of Oriented Gradients) özellik çıkarımı.

Levhanın şeklini ve iç desenini ("STOP" yazısı, "30" rakamı, yaya figürü, kasis sembolü)
gradyan yönlerinin dağılımı olarak tek bir sabit uzunluklu vektöre çevirir.
Parametreler docs/Feature_Extraction_Methods.md Bölüm 4.3 ile aynıdır:

  Görüntü       64 x 64 gri (preprocess ile)
  Hücre          8 x 8 piksel        -> 8 x 8 = 64 hücre
  Blok           2 x 2 hücre (16 px) -> 7 x 7 = 49 blok (adım 1 hücre = 8 px)
  Yön kutusu     9, 0-180 derece (işaretsiz gradyan)
  Normalizasyon  L2-Hys (eşik 0.2), blok bazında
  Vektör boyu    7 x 7 x (2 x 2 x 9) = 1764

Sadece NumPy + OpenCV temel fonksiyonlarıyla yazıldı: OpenCV 5'te cv2.HOGDescriptor ana
paketten çıkarıldı (requirements.txt'te opencv-python sürümü sabit değil), scikit-image de
kurulu değil. Ek paket gerekmez.

Kullanım (kodda):
  from src.feature_extraction.hog import extract_hog, extract_hog_batch
  vec = extract_hog(crop)                 # (1764,) float32, crop: herhangi boyutta BGR/BGRA/gri kesit
  X = extract_hog_batch([crop1, crop2])   # (2, 1764) -> sınıflandırıcıya X olarak

Görselleştirme (komut satırı, proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.feature_extraction.hog levha1.png levha2.png
  -> experiments/results/hog/ altına  giriş | 64x64 gri | HOG  görseli yazar
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.feature_extraction.preprocess import preprocess, read_image, write_image

HOG_PARAMS = {
    "win_size": (64, 64),     # (genişlik, yükseklik) = preprocess çıktısı
    "cell_size": (8, 8),
    "block_size": (16, 16),   # 2 x 2 hücre
    "block_stride": (8, 8),   # 1 hücre
    "nbins": 9,
    "l2hys_threshold": 0.2,
}


def _descriptor_length(p=HOG_PARAMS):
    (ww, wh), (bw, bh), (sw, sh), (cw, ch) = (p["win_size"], p["block_size"],
                                              p["block_stride"], p["cell_size"])
    blocks = ((ww - bw) // sw + 1) * ((wh - bh) // sh + 1)
    return blocks * (bw // cw) * (bh // ch) * p["nbins"]


HOG_LENGTH = _descriptor_length()        # 1764


def cell_histograms(gray, p=HOG_PARAMS):
    """
    Adım 3-6: gradyan, büyüklük/yön, hücrelere bölme, hücre başına yön histogramı.

    gray : 2B görüntü (uint8 ya da float), boyutu hücre boyutunun katı
    Döner: (hücre_satır, hücre_sütun, nbins) float32
    Her pikselin büyüklüğü, açısına en yakın iki yön kutusuna doğrusal olarak paylaştırılır.
    """
    g = gray.astype(np.float32)
    k = np.array([[-1, 0, 1]], np.float32)
    # [-1, 0, 1] türevi; kenar pikselleri komşuyu tekrar ederek (BORDER_REPLICATE)
    gx = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.filter2D(g, -1, k.T, borderType=cv2.BORDER_REPLICATE)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180.0                                   # işaretsiz gradyan: 0-180

    nb = p["nbins"]
    width = 180.0 / nb                                  # 20 derece
    pos = ang / width - 0.5                             # kutu merkezleri 10, 30, ..., 170
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    lo_bin, hi_bin = lo % nb, (lo + 1) % nb             # 0 ve 180 komşu (döngüsel)

    cw, ch = p["cell_size"]
    rows, cols = g.shape[0] // ch, g.shape[1] // cw
    cell_id = (np.arange(rows * ch)[:, None] // ch) * cols + (np.arange(cols * cw)[None, :] // cw)
    hist = np.zeros((rows * cols, nb), np.float32)
    np.add.at(hist, (cell_id, lo_bin[:rows * ch, :cols * cw]), (mag * (1 - frac))[:rows * ch, :cols * cw])
    np.add.at(hist, (cell_id, hi_bin[:rows * ch, :cols * cw]), (mag * frac)[:rows * ch, :cols * cw])
    return hist.reshape(rows, cols, nb)


def _blocks_l2hys(hist, p=HOG_PARAMS):
    """Adım 7-8: 2x2 hücrelik blokları L2-Hys ile normalize edip art arda ekler."""
    bx = p["block_size"][0] // p["cell_size"][0]
    by = p["block_size"][1] // p["cell_size"][1]
    sx = p["block_stride"][0] // p["cell_size"][0]
    sy = p["block_stride"][1] // p["cell_size"][1]
    rows, cols, _ = hist.shape
    eps, clip = 1e-6, p["l2hys_threshold"]
    feats = []
    for r in range(0, rows - by + 1, sy):
        for c in range(0, cols - bx + 1, sx):
            v = hist[r:r + by, c:c + bx].reshape(-1)
            v = v / np.sqrt((v * v).sum() + eps ** 2)        # L2
            v = np.minimum(v, clip)                          # Hys: büyük değerleri kırp
            v = v / np.sqrt((v * v).sum() + eps ** 2)        # tekrar L2
            feats.append(v)
    return np.concatenate(feats).astype(np.float32)


def extract_hog(crop_img):
    """
    Bir levha kesitinden HOG özellik vektörü çıkarır.

    crop_img : uint8 BGR / BGRA / gri görüntü, herhangi bir boyut
    Döner    : (1764,) float32, her 36'lık blok L2-Hys ile normalize
    """
    gray = preprocess(crop_img, size=HOG_PARAMS["win_size"], color_space="gray", normalize=False)
    return _blocks_l2hys(cell_histograms(gray))


def extract_hog_batch(crops):
    """Kesit listesinden (N, 1764) özellik matrisi üretir."""
    if len(crops) == 0:
        return np.empty((0, HOG_LENGTH), np.float32)
    return np.stack([extract_hog(c) for c in crops])


# ---------------------------------------------------------------- görselleştirme

def draw_hog(gray, view=384):
    """
    Her hücreye, o hücredeki kenar yönlerini gösteren çizgiler çizer (kenar, gradyana diktir).
    Çizgi parlaklığı o yöndeki gradyan gücüyle orantılıdır; en güçlü yön en parlak çizgidir.
    """
    hist = cell_histograms(gray)
    nb = HOG_PARAMS["nbins"]
    rows, cols, _ = hist.shape
    canvas = np.zeros((view, view), np.float32)
    top = np.percentile(hist, 99) or 1.0                   # tek bir aşırı değer her şeyi karartmasın
    step_y, step_x = view / rows, view / cols
    radius = min(step_x, step_y) / 2 - 1
    for r in range(rows):
        for c in range(cols):
            cy, cx = (r + 0.5) * step_y, (c + 0.5) * step_x
            for k in np.argsort(hist[r, c]):               # güçlü yönler en son, üstte çizilsin
                w = min(1.0, float(hist[r, c, k] / top))
                if w < 0.05:
                    continue
                theta = np.deg2rad((k + 0.5) * 180.0 / nb + 90.0)
                dx, dy = radius * np.cos(theta), radius * np.sin(theta)
                cv2.line(canvas, (int(round(cx - dx)), int(round(cy - dy))),
                         (int(round(cx + dx)), int(round(cy + dy))), w, 2, cv2.LINE_AA)
    return (np.clip(canvas, 0, 1) * 255).astype(np.uint8)


def visualize(crop_img, view=384, title=None):
    """Giriş kesiti | 64x64 gri | HOG çizimi, yan yana tek görsel (BGR)."""
    gray = preprocess(crop_img, size=HOG_PARAMS["win_size"], color_space="gray", normalize=False)
    orig = preprocess(crop_img, size=HOG_PARAMS["win_size"], color_space="bgr", normalize=False)
    h, w = crop_img.shape[:2]
    tiles = [
        (cv2.resize(orig, (view, view), interpolation=cv2.INTER_NEAREST), f"giris {w}x{h}"),
        (cv2.cvtColor(cv2.resize(gray, (view, view), interpolation=cv2.INTER_NEAREST),
                      cv2.COLOR_GRAY2BGR), "64x64 gri"),
        (cv2.cvtColor(draw_hog(gray, view), cv2.COLOR_GRAY2BGR),
         f"HOG {HOG_LENGTH} boyut"),
    ]
    out = []
    for img, text in tiles:
        bar = np.full((28, view, 3), 255, np.uint8)
        cv2.putText(bar, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(np.vstack([bar, img]))
    panel = np.hstack(out)
    if title:
        bar = np.full((32, panel.shape[1], 3), 230, np.uint8)
        cv2.putText(bar, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
        panel = np.vstack([bar, panel])
    return panel


def main(argv=None):
    parser = argparse.ArgumentParser(description="HOG özellik vektörü ve görselleştirme")
    parser.add_argument("images", nargs="+", help="Levha kesiti görüntü dosyaları")
    parser.add_argument("--out", default="experiments/results/hog")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = HOG_PARAMS
    print(f"HOG: pencere {p['win_size']}, hücre {p['cell_size']}, blok {p['block_size']}, "
          f"adım {p['block_stride']}, {p['nbins']} yön (0-180), L2-Hys {p['l2hys_threshold']} "
          f"-> {HOG_LENGTH} boyut")
    for path in args.images:
        img = read_image(path)
        if img is None:
            print(f"Okunamadı: {path}")
            continue
        vec = extract_hog(img)
        target = out_dir / f"{Path(path).stem}_hog.png"
        write_image(target, visualize(img, title=Path(path).name))
        print(f"{Path(path).name}: giriş {img.shape[1]}x{img.shape[0]} -> vektör {vec.shape} "
              f"[{vec.min():.3f}, {vec.max():.3f}]  -> {target}")


if __name__ == "__main__":
    main()
