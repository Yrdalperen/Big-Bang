"""
HOG hızlandırma testi: yeni (toplu) extract_hog, eski (yavaş, kesit kesit) sürümle
AYNI vektörü vermeli. Eğitilmiş modeller eski vektörle eğitildi; içerik değişirse
hata vermeden yanlış çalışırlar (HSV'de yaşandı).

Çalıştırma (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m test.test_hog
"""
import json
from pathlib import Path

import cv2
import numpy as np

from src.feature_extraction.hog import HOG_LENGTH, extract_hog, extract_hog_batch
from src.feature_extraction.preprocess import preprocess, read_image

TOL = 1e-5


# ---------------------------------------------------------------- referans (ESKİ sürüm)
# Hızlandırmadan önceki hog.py'nin birebir kopyası. DEĞİŞTİRMEYİN: testin ölçüsü bu.
def _ref_cell_histograms(gray, nb=9, cell=8):
    g = gray.astype(np.float32)
    k = np.array([[-1, 0, 1]], np.float32)
    gx = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.filter2D(g, -1, k.T, borderType=cv2.BORDER_REPLICATE)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    ang = ang % 180.0
    pos = ang / (180.0 / nb) - 0.5
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    lo_bin, hi_bin = lo % nb, (lo + 1) % nb
    rows, cols = g.shape[0] // cell, g.shape[1] // cell
    cell_id = (np.arange(rows * cell)[:, None] // cell) * cols + (np.arange(cols * cell)[None, :] // cell)
    hist = np.zeros((rows * cols, nb), np.float32)
    np.add.at(hist, (cell_id, lo_bin), mag * (1 - frac))
    np.add.at(hist, (cell_id, hi_bin), mag * frac)
    return hist.reshape(rows, cols, nb)


def _ref_blocks(hist, clip=0.2, eps=1e-6):
    rows, cols, _ = hist.shape
    feats = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            v = hist[r:r + 2, c:c + 2].reshape(-1)
            v = v / np.sqrt((v * v).sum() + eps ** 2)
            v = np.minimum(v, clip)
            v = v / np.sqrt((v * v).sum() + eps ** 2)
            feats.append(v)
    return np.concatenate(feats).astype(np.float32)


def reference_hog(crop_img):
    gray = preprocess(crop_img, size=(64, 64), color_space="gray", normalize=False)
    return _ref_blocks(_ref_cell_histograms(gray))


# ---------------------------------------------------------------- test verisi
def random_crops(n=100, seed=0):
    """Farklı boyut ve kanal sayılarında rastgele kesitler (20-250 px)."""
    rng = np.random.default_rng(seed)
    crops = []
    for i in range(n):
        h, w = rng.integers(20, 251, 2)
        ch = (3, 4, 1)[i % 3]
        img = rng.integers(0, 256, (h, w, ch), np.uint8)
        crops.append(img[:, :, 0] if ch == 1 else img)
    crops[0] = np.zeros((30, 30, 3), np.uint8)          # düz siyah (gradyan yok)
    crops[1] = np.full((25, 40, 3), 255, np.uint8)      # düz beyaz
    return crops


def real_crops(n=100, root=Path("data/processed")):
    """Varsa gerçek kesitler (data/processed). Yoksa boş liste."""
    out = []
    if not root.exists():
        return out
    for s in sorted(root.iterdir()):
        if (s / "crops.json").exists():
            for r in json.loads((s / "crops.json").read_text(encoding="utf-8"))[:5]:
                img = read_image(s / "crops" / r["file"])
                if img is not None:
                    out.append(img)
        if len(out) >= n:
            break
    return out[:n]


def check(name, crops):
    ref = np.stack([reference_hog(c) for c in crops])
    single = np.stack([extract_hog(c) for c in crops])
    batch = extract_hog_batch(crops)
    assert single.shape == batch.shape == (len(crops), HOG_LENGTH)
    assert single.dtype == batch.dtype == np.float32
    d1, d2 = np.abs(single - ref).max(), np.abs(batch - ref).max()
    ok = np.allclose(single, ref, atol=TOL) and np.allclose(batch, ref, atol=TOL)
    print(f"  {name:10s} {len(crops):4d} kesit | en büyük fark: tekli {d1:.1e}, toplu {d2:.1e} "
          f"-> {'GEÇTİ' if ok else 'KALDI'}")
    return ok


def main():
    print(f"Yeni HOG == eski HOG (tolerans {TOL}):")
    ok = check("rastgele", random_crops())
    real = real_crops()
    if real:
        ok &= check("gerçek", real)
    else:
        print("  gerçek     data/processed yok, atlandı")
    assert extract_hog_batch([]).shape == (0, HOG_LENGTH)
    print("SONUÇ:", "GEÇTİ" if ok else "KALDI")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
