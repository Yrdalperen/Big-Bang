"""
Tek seferlik: meta.json'u olan oturumlardaki PNG görüntüleri JPEG'e çevirir.
Her görüntü başarıyla yazıldıktan SONRA PNG'si silinir; meta.json güncellenir.

Kullanım:  .\run tojpg
"""
import json
from pathlib import Path

import cv2

QUALITY = 95


def main(argv=None):
    total = 0
    for meta_file in sorted(Path("data/raw").glob("*/meta.json")):
        session = meta_file.parent
        pngs = sorted((session / "rgb").glob("*.png"))
        if not pngs:
            continue                                   # zaten çevrilmiş ya da boş
        for png in pngs:
            img = cv2.imread(str(png))
            if img is None:
                raise RuntimeError(f"Okunamadı: {png}")
            ok = cv2.imwrite(str(png.with_suffix(".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            if not ok:
                raise RuntimeError(f"Yazılamadı: {png.with_suffix('.jpg')}")
            png.unlink()                               # JPEG yazıldıktan sonra PNG'yi sil
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["image_format"], meta["jpeg_quality"] = "jpg", QUALITY
        meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        total += len(pngs)
        print(f"{session.name}: {len(pngs)} görüntü")
    print(f"Toplam {total} görüntü JPEG'e çevrildi.")


if __name__ == "__main__":
    main()