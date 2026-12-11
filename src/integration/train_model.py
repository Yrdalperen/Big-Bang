"""Hat (pipeline) için bir sınıflandırıcı eğitip dosyaya kaydeder.

Deney yapmaz, sadece "kullanıma hazır" bir model üretir. Deneyler için:
src/machine_learning/train_experiment.py (Ceren).

Özellik çıkarma ve veri okuma Ceren'in kodundan alınır; böylece eğitimde ve hatta
AYNI özellik fonksiyonu kullanılır.

Çıktı (varsayılan experiments/models/):
  <ad>.joblib      eğitilmiş model
  <ad>.json        modelin nasıl üretildiği (algoritma, özellikler, veri, sınıflar)

Kullanım (repo kökünden):
  python -m src.integration.train_model --algo svm --features hog hsv --weather ClearNoon --blur 0
  python -m src.integration.train_model --algo rf --features hog hsv --parts train val
"""
import argparse
import json
import time
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path


from src.machine_learning.base_classifier import SINIF_ADLARI
from src.machine_learning.dataset_index import (RAW_DIR, SPLIT_FILE, build_index,
                                                load_split, select)
from src.machine_learning.train_experiment import build_xy, make_model
from src.feature_extraction.features import FEATURE_NAMES

MODELS_DIR = Path("experiments/models")


def load_negatives(paths, parts, weather, blur):
    """make_negatives çıktısı CSV'lerden sınıf 0 satırlarını okur.
    Seçilen parçalar (--parts), hava ve blur dışındaki satırlar atılır."""
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["part"] not in parts:
                    continue
                if weather and r["weather"] not in weather:
                    continue
                if blur is not None and abs(float(r["blur"]) - blur) > 1e-9:
                    continue
                for k in ("x1", "y1", "x2", "y2", "cls"):
                    r[k] = int(r[k])
                r["blur"] = float(r["blur"])
                rows.append(r)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Hat için model eğit ve kaydet")
    p.add_argument("--algo", choices=["svm", "rf", "knn"], default="svm")
    p.add_argument("--features", nargs="+", choices=list(FEATURE_NAMES), default=["hog", "hsv"])
    p.add_argument("--parts", nargs="+", default=["train"], choices=["train", "val"],help="Hangi ayrım parçalarıyla eğitilsin (test ASLA)")
    p.add_argument("--weather", nargs="+", default=None)
    p.add_argument("--blur", type=float, default=None)
    p.add_argument("--min-side", type=int, default=20)
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--name", default=None, help="model dosyası adı (varsayılan: algo_özellikler)")
    p.add_argument("--negatives", nargs="+", default=None,
                   help="sınıf 0 örnekleri: make_negatives çıktısı CSV dosya(lar)ı")
    args = p.parse_args(argv)

    split = load_split(SPLIT_FILE)
    rows = build_index(Path(args.raw))
    data = []
    for part in args.parts:
        data += select(rows, split, part, args.weather, args.blur, args.min_side)
    if not data:
        raise SystemExit("Seçime uyan kutu yok.")
    if args.negatives:
        neg = load_negatives(args.negatives, args.parts, args.weather, args.blur)
        print(f"Sınıf 0 (levha değil): {len(neg)} örnek ({', '.join(args.negatives)})")
        if not neg:
            raise SystemExit("Negatif CSV'de seçime uyan satır yok (parça / hava / blur?).")
        data += neg
    print(f"{len(data)} kutu ({', '.join(args.parts)}) → özellik çıkarılıyor...")

    X, y, _, _ = build_xy(data, args.features, args.raw)
    print(f"X: {X.shape}  sınıflar: {dict(sorted(Counter(y.tolist()).items()))}")

    t0 = time.perf_counter()
    model = make_model(args.algo).fit(X, y)
    print(f"Eğitim: {time.perf_counter() - t0:.1f} sn")

    name = args.name or f"{args.algo}_{'-'.join(args.features)}"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODELS_DIR / f"{name}.joblib")
    meta = {
        "algo": args.algo,
        "features": args.features,
        "feature_length": int(X.shape[1]),
        "classes": {int(c): SINIF_ADLARI[int(c)] for c in sorted(set(y.tolist()))},
        "trained_on": {"parts": args.parts, "weather": args.weather, "blur": args.blur,
                       "min_side": args.min_side, "n_samples": int(len(y)),
                       "per_class": {int(k): v for k, v in Counter(y.tolist()).items()},
                       "negatives": args.negatives
                       },
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (MODELS_DIR / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print(f"Kaydedildi: {MODELS_DIR / name}.joblib (+ .json)")


if __name__ == "__main__":
    main()