"""detect() varyantları: JSON'u değiştirmeden aynı kodu farklı ayarlarla çalıştırmak için.

Kaan'ın yeni özellikleri (konum filtresi, gökyüzü kırpma, paralel aday üretimi, karma MSER)
JSON'dan açılıp kapanabiliyor. Bu dosya ayarın bir KOPYASINI değiştirip detect()'e verir;
experiments/configs/image_processing.json ve src/image_processing/ değişmez.

Varyantlar (pipeline / make_negatives / live'a --detector ile verilir):
  experiments.scripts.detect_variants:onceki      PR #23 öncesi: konum, kırpma, paralel, karma kapalı;
                                                  MSER tam boyut (PR #19 davranışı)
  experiments.scripts.detect_variants:mser_tam    bugünkü ayar, ama MSER tam boyut (scale 1, karma kapalı)
  experiments.scripts.detect_variants:karma       bugünkü ayar (= src.image_processing.detect:detect)
  experiments.scripts.detect_variants:mser_yarim  bugünkü ayar, ama MSER yarım boyut (karma kapalı)

Örnek:
  python -m src.integration.pipeline --model rf_hh_f1 --detector experiments.scripts.detect_variants:onceki ...
"""
import copy

from src.image_processing.config import load_config
from src.image_processing.detect import detect


def _make(**changes):
    """Ayarın bir kopyasını oluşturur; changes: "a.b.c" yolu -> yeni değer."""
    cfg = copy.deepcopy(load_config())
    for path, value in changes.items():
        node = cfg
        *parents, key = path.split(".")
        for p in parents:
            node = node[p]
        if key not in node:
            raise KeyError(f"JSON'da yok: {path}")     # yanlış yazılan anahtar sessizce geçmesin
        node[key] = value
    return lambda img: detect(img, cfg)


onceki = _make(**{
    "filters.position.enabled": False,
    "preprocess.roi.enabled": False,
    "parallel": False,
    "hiz_30_candidates.mser.scale": 1.0,
    "hiz_30_candidates.mser.full_band.enabled": False,
})
mser_tam = _make(**{
    "hiz_30_candidates.mser.scale": 1.0,
    "hiz_30_candidates.mser.full_band.enabled": False,
})
karma = _make()
mser_yarim = _make(**{
    "hiz_30_candidates.mser.full_band.enabled": False,
})
buyuk_kutu = _make(**{
    "filters.dedupe_larger.enabled": True,   # Kaan PR #32: tekrar silmede büyük kutuyu tut (IoU 0.9)
})
beyazlik = _make(**{
    "filters.sign_color.enabled": True,      # Kaan PR #32: 30 grubunda beyaz piksel oranı
    "filters.sign_color.min_ratio": 0.005,   # Kaan'ın en iyi satırı: beyaz [40, 90], oran 0,005
})
ic_ice = _make(**{
    "filters.containment.enabled": True,     # Kaan PR #32: iç içe kutuda küçüğü at (oran 0,5)
})