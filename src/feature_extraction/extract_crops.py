"""
data/raw oturumlarındaki etiketli levhaları kesip data/processed altına kaydeder.

Klasör adları ham veriyle birebir aynıdır, böylece her kesitin hangi oturumdan
(harita, hava, blur, tarih) geldiği klasör adından okunur:

  data/raw/Town15_CloudyNoon_b0_20261204_230729/        (giriş, Dataset_Kullanim.md)
  ├── meta.json
  ├── rgb/004512.jpg
  └── labels/004512.json

  data/processed/Town15_CloudyNoon_b0_20261204_230729/  (çıkış)
  ├── meta.json          <- ham oturumdan kopya
  ├── crops.json         <- her kesitin etiketi: file, frame, cls, name, key, box, distance, cos, occlusion
  └── crops/
      ├── 004512_0.png   <- {kare numarası}_{karedeki levha sırası}.png
      └── ...

Kesitler kayıpsız PNG olarak, orijinal boyutunda saklanır. Boyutlandırma ve renk uzayı
özellik çıkarımında preprocess() ile yapılır; istenirse --size ile burada da yapılabilir.

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.feature_extraction.extract_crops
  .venv\\Scripts\\python.exe -m src.feature_extraction.extract_crops --size 64 64
  .venv\\Scripts\\python.exe -m src.feature_extraction.extract_crops --sessions Town15_ClearNoon_b0_*
"""
import argparse
import json
import shutil
from pathlib import Path

from src.feature_extraction.preprocess import crop, preprocess, read_image, write_image

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
LABEL_FIELDS = ("cls", "name", "key", "box", "distance", "cos", "occlusion")


def _find_frame(session, stem):
    """Etiketin görüntüsünü bulur (veri seti v1: .jpg; eski oturumlar: .png)."""
    for ext in (".jpg", ".png"):
        path = session / "rgb" / f"{stem}{ext}"
        if path.exists():
            return path
    return None


def extract_session(session, out_root=PROCESSED_DIR, size=None, overwrite=False):
    """
    Tek bir ham oturumu işler. Döner: (kaydedilen kesit sayısı, atlanan kutu sayısı)
    ya da oturum zaten işlenmişse ve overwrite=False ise None.
    """
    out = Path(out_root) / session.name
    if (out / "crops.json").exists() and not overwrite:
        return None
    if out.exists():
        shutil.rmtree(out)
    (out / "crops").mkdir(parents=True)
    if (session / "meta.json").exists():
        shutil.copy2(session / "meta.json", out / "meta.json")

    records, skipped = [], 0
    for label_file in sorted((session / "labels").glob("*.json")):
        label = json.loads(label_file.read_text(encoding="utf-8"))
        if not label.get("signs"):
            continue
        frame_path = _find_frame(session, label_file.stem)
        image = read_image(frame_path) if frame_path else None
        if image is None:
            print(f"  Görüntü okunamadı: {session.name}/rgb/{label_file.stem}")
            skipped += len(label["signs"])
            continue
        for i, sign in enumerate(label["signs"]):
            roi = crop(image, sign["box"])
            if roi is None:
                skipped += 1
                continue
            if size:
                roi = preprocess(roi, size=size, normalize=False)
            name = f"{label_file.stem}_{i}.png"
            write_image(out / "crops" / name, roi)
            rec = {"file": name, "frame": label.get("frame", int(label_file.stem))}
            rec.update({k: sign[k] for k in LABEL_FIELDS if k in sign})
            records.append(rec)

    (out / "crops.json").write_text(json.dumps(records, indent=1, ensure_ascii=False),
                                    encoding="utf-8")
    return len(records), skipped


def main(argv=None):
    parser = argparse.ArgumentParser(description="Ham oturumlardan levha kesitlerini çıkarır")
    parser.add_argument("--raw", default=str(RAW_DIR), help="Ham veri klasörü (varsayılan data/raw)")
    parser.add_argument("--out", default=str(PROCESSED_DIR),
                        help="Çıkış klasörü (varsayılan data/processed)")
    parser.add_argument("--sessions", nargs="*", default=["*"],
                        help="Sadece bu oturumlar (glob deseni olabilir), varsayılan hepsi")
    parser.add_argument("--size", type=int, nargs=2, metavar=("W", "H"),
                        help="Verilirse kesitler bu boyuta getirilip kaydedilir")
    parser.add_argument("--overwrite", action="store_true",
                        help="Daha önce işlenmiş oturumları yeniden işle")
    args = parser.parse_args(argv)

    raw = Path(args.raw)
    sessions = sorted({s for pattern in args.sessions for s in raw.glob(pattern)
                       if (s / "labels").is_dir()})
    if not sessions:
        print(f"{raw} içinde labels/ klasörü olan oturum bulunamadı. "
              "Veri setini Drive'dan indirip data/raw/ altına koyun (bkz. docs/Dataset_Kullanim.md).")
        return
    size = tuple(args.size) if args.size else None

    total = 0
    for n, session in enumerate(sessions, 1):
        result = extract_session(session, args.out, size, args.overwrite)
        if result is None:
            print(f"[{n}/{len(sessions)}] {session.name}: zaten işlenmiş, atlandı (--overwrite)")
            continue
        saved, skipped = result
        total += saved
        extra = f", {skipped} kutu atlandı" if skipped else ""
        print(f"[{n}/{len(sessions)}] {session.name}: {saved} kesit{extra}")
    print(f"Bitti: {total} kesit -> {args.out}")


if __name__ == "__main__":
    main()
