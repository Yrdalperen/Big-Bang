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


def _gradients(g):
    """[-1, 0, 1] türevi, kenarlarda komşuyu tekrar ederek (BORDER_REPLICATE ile aynı).
    g: (N, H, W) float32. Dilimleme ile tüm kesitler için tek seferde."""
    gx = np.empty_like(g)
    gy = np.empty_like(g)
    gx[:, :, 1:-1] = g[:, :, 2:] - g[:, :, :-2]
    gx[:, :, 0] = g[:, :, 1] - g[:, :, 0]
    gx[:, :, -1] = g[:, :, -1] - g[:, :, -2]
    gy[:, 1:-1, :] = g[:, 2:, :] - g[:, :-2, :]
    gy[:, 0, :] = g[:, 1, :] - g[:, 0, :]
    gy[:, -1, :] = g[:, -1, :] - g[:, -2, :]
    return gx, gy


def cell_histograms_batch(grays, p=HOG_PARAMS):
    """
    Adım 3-6: gradyan, büyüklük/yön, hücrelere bölme, hücre başına yön histogramı.

    grays: (N, H, W) gri görüntüler (uint8 ya da float), H ve W hücre boyutunun katı
    Döner: (N, hücre_satır, hücre_sütun, nbins) float32
    Her pikselin büyüklüğü, açısına en yakın iki yön kutusuna doğrusal olarak paylaştırılır.
    Hız: piksel oyları np.bincount ile TEK geçişte toplanır (np.add.at çok yavaştı).
    """
    g = np.asarray(grays, np.float32)
    n, h, w = g.shape
    gx, gy = _gradients(g)
    # cartToPolar 2B ister: N görüntüyü alt alta (N*H, W) olarak verip geri açıyoruz
    mag, ang = cv2.cartToPolar(gx.reshape(n * h, w), gy.reshape(n * h, w), angleInDegrees=True)
    mag, ang = mag.reshape(n, h, w), ang.reshape(n, h, w) % 180.0   # işaretsiz: 0-180

    nb = p["nbins"]
    pos = ang / (180.0 / nb) - 0.5                      # kutu merkezleri 10, 30, ..., 170
    lo = np.floor(pos).astype(np.int64)
    frac = pos - lo
    lo_bin, hi_bin = lo % nb, (lo + 1) % nb             # 0 ve 180 komşu (döngüsel)

    cw, ch = p["cell_size"]
    rows, cols = h // ch, w // cw
    # Her pikselin "kesit, hücre" numarası -> histogram dizisinde satır numarası
    cell = (np.arange(h)[:, None] // ch) * cols + (np.arange(w)[None, :] // cw)
    base = (np.arange(n)[:, None, None] * (rows * cols) + cell[None]) * nb
    size = n * rows * cols * nb
    hist = (np.bincount((base + lo_bin).ravel(), (mag * (1 - frac)).ravel(), size)
            + np.bincount((base + hi_bin).ravel(), (mag * frac).ravel(), size))
    return hist.astype(np.float32).reshape(n, rows, cols, nb)


def cell_histograms(gray, p=HOG_PARAMS):
    """Tek görüntü için: (hücre_satır, hücre_sütun, nbins). Görselleştirme kullanır."""
    return cell_histograms_batch(np.asarray(gray)[None], p)[0]


def _blocks_l2hys_batch(hist, p=HOG_PARAMS):
    """
    Adım 7-8: 2x2 hücrelik blokları L2-Hys ile normalize edip art arda ekler.
    hist: (N, satır, sütun, nbins) -> (N, HOG_LENGTH)

    Döngü yerine dilimleme: her bloğun 4 hücresi (sol üst, sağ üst, sol alt, sağ alt)
    dört kaydırılmış dilim olarak yan yana konur -> (N, 7, 7, 36), hepsi birden normalize.
    Sıra eski döngüyle aynıdır: bloklar satır satır, blok içinde hücreler satır satır.
    """
    bx = p["block_size"][0] // p["cell_size"][0]
    by = p["block_size"][1] // p["cell_size"][1]
    sx = p["block_stride"][0] // p["cell_size"][0]
    sy = p["block_stride"][1] // p["cell_size"][1]
    n, rows, cols, _ = hist.shape
    br, bc = (rows - by) // sy + 1, (cols - bx) // sx + 1
    parts = [hist[:, i:i + (br - 1) * sy + 1:sy, j:j + (bc - 1) * sx + 1:sx]
             for i in range(by) for j in range(bx)]
    v = np.concatenate(parts, axis=-1)                   # (N, br, bc, by*bx*nbins)
    eps, clip = 1e-6, p["l2hys_threshold"]
    v = v / np.sqrt((v * v).sum(-1, keepdims=True) + eps ** 2)   # L2
    v = np.minimum(v, clip)                                       # Hys: büyük değerleri kırp
    v = v / np.sqrt((v * v).sum(-1, keepdims=True) + eps ** 2)   # tekrar L2
    return v.reshape(n, -1).astype(np.float32)


def extract_hog_batch(crops):
    """
    Kesit listesinden (N, 1764) özellik matrisi. Kesitler sadece 64x64 griye getirilirken
    tek tek işlenir; gradyan, histogram ve bloklar HEPSİ İÇİN BİRDEN hesaplanır.
    """
    if len(crops) == 0:
        return np.empty((0, HOG_LENGTH), np.float32)
    size = HOG_PARAMS["win_size"]
    grays = np.stack([preprocess(c, size=size, color_space="gray", normalize=False)
                      for c in crops])
    return _blocks_l2hys_batch(cell_histograms_batch(grays))


def extract_hog(crop_img):
    """
    Bir levha kesitinden HOG özellik vektörü çıkarır.

    crop_img : uint8 BGR / BGRA / gri görüntü, herhangi bir boyut
    Döner    : (1764,) float32, her 36'lık blok L2-Hys ile normalize
    """
    return extract_hog_batch([crop_img])[0]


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
