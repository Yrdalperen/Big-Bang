"""
Eğitim / deney scripti (machine_learning modülü)

Ne yapar?
  1) dataset_index'ten seçilen levha kutularını okur, kırpımı 64x64'e getirir.
  2) Özellik çıkarır: src/feature_extraction/features.py -> extract_features
     (hog: HOG 1764, hsv: HSV renk histogramı 32, shape: geometrik 7). Hat (integration/pipeline) da aynı
     fonksiyonu kullanır.
  3) Seçilen algoritmayı (svm / rf / knn) levha(key)-gruplu çapraz doğrulama ile
     train+val üzerinde dener. Aynı levha hem eğitimde hem doğrulamada olmaz.
  4) --final verilirse train+val ile eğitip TEST'te SADECE BİR KEZ ölçer.

Kutu boyutu (kısa kenar, piksel):
  --min-side varsayılanı 20: hat (train_model, pipeline) da 20 px altını kullanmıyor,
  sonuçlar karşılaştırılabilsin diye. Her ölçümde "Boyut bazında" tablosu çıkar
  (10-15, 15-20, 20-25, 25-30, 30-40, 40+ px).

Küçük kutular için iki varyant (A3):
  (a) sadece >=20 px ile eğit, küçükleri de ölç (VAL'da):
      --min-side 20 --eval-min-side 10
  (b) >=10 px ile eğit ve ölç:
      --min-side 10

Sınıf 0 ("levha değil", A1):
  --negatives <csv ...>  make_negatives çıktısı CSV dosyaları. Eğitime/ölçüme sınıf 0
  örnekleri eklenir; raporda sınıf 0 için precision/recall ve karmaşıklık matrisi çıkar.
  Negatifler yalnızca train ve val için üretilir (test'e dokunulmaz), bu yüzden
  sınıf 0 --final test ölçümünde yer almaz.
    --negatives experiments\\results\\negatives\\random_train_k5.csv experiments\\results\\negatives\\random_val_k5.csv

Negatiflerin gruplanması (sadece çapraz doğrulamada, --neg-group):
  session (varsayılan): negatifler oturum bazında gruplanır (bg@<oturum>).
  route: negatifler rota bazında gruplanır (bg@<harita>_<spawn>). Aynı rotanın
         6 hava varyantı aynı arka planı gösterir; rota gruplamasında hepsi aynı
         katta kalır, model test ettiği arka planı eğitimde görmez (daha sıkı ölçüm).

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.machine_learning.train_experiment --algo svm --features hog
  .venv\\Scripts\\python.exe -m src.machine_learning.train_experiment --algo rf --features hog hsv --weather ClearNoon --blur 0
  .venv\\Scripts\\python.exe -m src.machine_learning.train_experiment --algo svm --features hog --final
"""
import argparse
import json
from pathlib import Path

import numpy as np

# Özellikler feature_extraction modülünden gelir. extract_features burada da
# erişilebilir kalır (integration/pipeline buradan import ediyor).
from src.feature_extraction.features import FEATURE_NAMES, extract_features  # noqa: F401
from src.machine_learning.base_classifier import SINIF_ADLARI
from src.machine_learning.dataset_index import (RAW_DIR, SPLIT_FILE, build_index,
                                                load_crop, load_negatives, load_split,
                                                regroup_by_route, select)

RESULTS_DIR = Path("experiments/results")
DEFAULT_MIN_SIDE = 20

# Kısa kenara göre boyut grupları (alt sınır dahil, üst sınır hariç)
SIZE_BINS = [(0, 10, "<10 px"), (10, 15, "10-15 px"), (15, 20, "15-20 px"),
             (20, 25, "20-25 px"), (25, 30, "25-30 px"), (30, 40, "30-40 px"),
             (40, 10 ** 6, "40+ px")]


def build_xy(rows, names, raw_dir):
    """(X, y, gruplar, kullanılan_satırlar) döner. Okunamayan kırpımlar atlanır."""
    X, y, g, used = [], [], [], []
    for i, r in enumerate(rows):
        crop = load_crop(r, raw_dir)
        if crop is None:
            continue
        X.append(extract_features(crop, names))
        y.append(r["cls"])
        g.append(r["key"])
        used.append(r)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)} kutu işlendi")
    return np.array(X), np.array(y), np.array(g), used


def make_model(algo):
    if algo == "svm":
        from src.machine_learning.svm_classifier import SVMClassifier
        return SVMClassifier()
    if algo == "rf":
        from src.machine_learning.random_forest_classifier import RFClassifier
        return RFClassifier()
    from src.machine_learning.knn_classifier import KNNClassifier
    return KNNClassifier()


def report(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    labels = sorted(set(y_true) | set(y_pred))
    names = [SINIF_ADLARI[c] for c in labels]
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(classification_report(y_true, y_pred, labels=labels, target_names=names, zero_division=0))
    return acc, f1


def confusion(y_true, y_pred):
    """Karmaşıklık matrisini yazdırır (satır = gerçek, sütun = tahmin) ve sözlük döner."""
    from sklearn.metrics import confusion_matrix
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    names = [SINIF_ADLARI[c] for c in labels]
    w = max(len(n) for n in names)
    print("Karmaşıklık matrisi (satır = gerçek, sütun = tahmin):")
    print(" " * (w + 1) + "".join(f"{c:>8d}" for c in labels))
    for n, row in zip(names, cm):
        print(f"{n:>{w}s} " + "".join(f"{v:8d}" for v in row))
    return {"labels": [int(c) for c in labels], "matrix": cm.tolist()}


def per_condition(used, y_true, y_pred):
    """Hava/blur koşulu başına ayrı doğruluk ve makro-F1 tablosu."""
    from sklearn.metrics import accuracy_score, f1_score
    keys = sorted({(r["weather"], r["blur"]) for r in used})
    print(f"{'koşul':28s}{'kutu':>7s}{'doğruluk':>10s}{'makro-F1':>10s}")
    out = {}
    for w, b in keys:
        idx = [i for i, r in enumerate(used) if r["weather"] == w and r["blur"] == b]
        yt, yp = y_true[idx], y_pred[idx]
        acc = accuracy_score(yt, yp)
        f1 = f1_score(yt, yp, average="macro")
        print(f"{f'{w} (blur {b:g})':28s}{len(idx):7d}{acc:10.3f}{f1:10.3f}")
        out[f"{w}_b{b:g}"] = {"n": len(idx), "acc": acc, "macro_f1": f1}
    return out


def per_size(used, y_true, y_pred):
    """Kutunun kısa kenarına (piksel) göre ayrı doğruluk tablosu.

    '<10 px' satırı boşsa basılmaz. Küçük gruplarda (kutu sayısı az) sonuç
    güvenilmez; kutu sütununa bak.
    """
    from sklearn.metrics import accuracy_score, f1_score
    sides = np.array([min(r["x2"] - r["x1"], r["y2"] - r["y1"]) for r in used])
    print(f"{'boyut (kısa kenar)':28s}{'kutu':>7s}{'doğruluk':>10s}{'makro-F1':>10s}")
    out = {}
    for lo, hi, name in SIZE_BINS:
        idx = np.where((sides >= lo) & (sides < hi))[0]
        if len(idx) == 0:
            if lo != 0:
                print(f"{name:28s}{0:7d}{'-':>10s}{'-':>10s}")
            continue
        acc = accuracy_score(y_true[idx], y_pred[idx])
        f1 = f1_score(y_true[idx], y_pred[idx], average="macro")
        print(f"{name:28s}{len(idx):7d}{acc:10.3f}{f1:10.3f}")
        out[name] = {"n": int(len(idx)), "acc": acc, "macro_f1": f1}
    return out


def is_cross(args):
    return bool(args.eval_weather) or args.eval_blur is not None or args.eval_min_side is not None


def tag_of(args):
    w = "tum" if not args.weather else "-".join(args.weather)
    b = "hepsi" if args.blur is None else f"b{args.blur:g}"
    t = f"{args.algo}_{'-'.join(args.features)}_{w}_{b}_ms{args.min_side}"
    if args.negatives:
        t += "_neg"
        if args.neg_group == "route" and not is_cross(args):
            t += "-rota"
    if is_cross(args):
        ew = "tum" if not args.eval_weather else "-".join(args.eval_weather)
        eb = "hepsi" if args.eval_blur is None else f"b{args.eval_blur:g}"
        ems = args.min_side if args.eval_min_side is None else args.eval_min_side
        t += f"_val-{ew}_{eb}_ms{ems}"
    return t


def main(argv=None):
    p = argparse.ArgumentParser(description="Levha-gruplu CV / koşullar arası deney")
    p.add_argument("--algo", choices=["svm", "rf", "knn"], default="svm")
    p.add_argument("--features", nargs="+", choices=list(FEATURE_NAMES), default=["hog"])
    p.add_argument("--weather", nargs="+", default=None,
                   help="EĞİTİM hava koşulu/koşulları, örn. ClearNoon CloudyNoon (boş: hepsi)")
    p.add_argument("--blur", type=float, default=None, help="EĞİTİM blur değeri: 0 ya da 0.45 (boş: hepsi)")
    p.add_argument("--eval-weather", nargs="+", default=None,
                   help="Koşullar arası mod: VAL parçasında bu hava koşulunda ölç")
    p.add_argument("--eval-blur", type=float, default=None,
                   help="Koşullar arası mod: VAL parçasında bu blur değerinde ölç")
    p.add_argument("--eval-min-side", type=int, default=None,
                   help="Koşullar arası mod: VAL'da bu boyuttan büyük kutuları ölç "
                        "(varsayılan: --min-side). Örn. 20 ile eğit, 10 ile ölç")
    p.add_argument("--test-weather", nargs="+", default=None,
                   help="--final'da test için hava (varsayılan: --weather ile aynı)")
    p.add_argument("--test-blur", type=float, default=None,
                   help="--final'da test için blur (varsayılan: --blur ile aynı)")
    p.add_argument("--negatives", nargs="+", default=None,
                   help="sınıf 0 (levha değil) örnekleri: make_negatives çıktısı CSV dosya(lar)ı")
    p.add_argument("--neg-group", choices=["session", "route"], default="session",
                   help="Çapraz doğrulamada negatiflerin gruplanması: session (oturum, varsayılan) "
                        "ya da route (harita+spawn; aynı rotanın hava varyantları aynı katta kalır)")
    p.add_argument("--min-side", type=int, default=DEFAULT_MIN_SIDE,
                   help=f"kısa kenarı bundan küçük kutuları ele (piksel, varsayılan {DEFAULT_MIN_SIDE})")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--final", action="store_true", help="train+val ile eğit, TEST'te bir kez ölç")
    p.add_argument("--raw", default=str(RAW_DIR))
    p.add_argument("--split-file", default=str(SPLIT_FILE))
    args = p.parse_args(argv)

    rows = build_index(args.raw)
    split = load_split(args.split_file)
    result = {"algo": args.algo, "features": args.features, "weather": args.weather,
              "blur": args.blur, "min_side": args.min_side, "negatives": args.negatives}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------- Koşullar arası mod (TEST'e dokunmaz) ----------------
    if is_cross(args):
        ev_ms = args.min_side if args.eval_min_side is None else args.eval_min_side
        tr_rows = select(rows, split, "train", args.weather, args.blur, args.min_side)
        ev_rows = select(rows, split, "val", args.eval_weather, args.eval_blur, ev_ms)
        if args.negatives:
            tr_neg = load_negatives(args.negatives, ["train"], args.weather, args.blur, args.min_side)
            ev_neg = load_negatives(args.negatives, ["val"], args.eval_weather, args.eval_blur, ev_ms)
            print(f"Sınıf 0 (levha değil): eğitime {len(tr_neg)}, ölçüme {len(ev_neg)} örnek")
            if not tr_neg or not ev_neg:
                raise SystemExit("Negatif CSV'de seçime uyan satır yok (parça / hava / blur?).")
            tr_rows = tr_rows + tr_neg
            ev_rows = ev_rows + ev_neg
        print(f"Eğitim (train, >= {args.min_side} px) kutu: {len(tr_rows)}   "
              f"Ölçüm (val, >= {ev_ms} px) kutu: {len(ev_rows)}")
        if not tr_rows or not ev_rows:
            raise SystemExit("Seçime uyan kutu yok (filtreleri kontrol et).")
        print("Özellikler çıkarılıyor...")
        X, y, _, _ = build_xy(tr_rows, args.features, args.raw)
        Xe, ye, _, used = build_xy(ev_rows, args.features, args.raw)
        m = make_model(args.algo).fit(X, y)
        pred = m.predict(Xe)
        print("\n=== Koşullar arası ölçüm (VAL) ===")
        acc, f1 = report(ye, pred)
        print(f"Doğruluk: {acc:.3f}   Makro-F1: {f1:.3f}")
        result["confusion"] = confusion(ye, pred)
        result.update({"mode": "cross", "eval_weather": args.eval_weather,
                       "eval_blur": args.eval_blur, "eval_min_side": ev_ms,
                       "val_acc": acc, "val_macro_f1": f1})
        print("\n--- Koşul bazında ---")
        result["by_condition"] = per_condition(used, ye, pred)
        print("\n--- Boyut bazında ---")
        result["by_size"] = per_size(used, ye, pred)
        out = RESULTS_DIR / f"{tag_of(args)}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Sonuç yazıldı: {out}")
        return

    # ---------------- Levha-gruplu çapraz doğrulama ----------------
    dev_rows = (select(rows, split, "train", args.weather, args.blur, args.min_side)
                + select(rows, split, "val", args.weather, args.blur, args.min_side))
    if not dev_rows:
        raise SystemExit("Seçime uyan kutu yok (filtreleri kontrol et).")
    if args.negatives:
        neg = load_negatives(args.negatives, ["train", "val"], args.weather, args.blur, args.min_side)
        print(f"Sınıf 0 (levha değil): {len(neg)} örnek ({', '.join(args.negatives)})")
        if not neg:
            raise SystemExit("Negatif CSV'de seçime uyan satır yok (parça / hava / blur?).")
        if args.neg_group == "route":
            regroup_by_route(neg, args.raw)
        n_grp = len({r["key"] for r in neg})
        ad = "rota" if args.neg_group == "route" else "oturum"
        print(f"Negatif grupları ({ad} bazlı): {n_grp} grup")
        result["neg_group"] = args.neg_group
        result["neg_n_groups"] = n_grp
        dev_rows = dev_rows + neg
    print(f"Geliştirme (train+val, >= {args.min_side} px) kutu sayısı: {len(dev_rows)}")

    print("Özellikler çıkarılıyor...")
    X, y, g, used = build_xy(dev_rows, args.features, args.raw)
    print(f"X boyutu: {X.shape}")

    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros_like(y)  # her kutunun, kendisi eğitimde yokken alınan tahmini
    for k, (tr, va) in enumerate(cv.split(X, y, groups=g), 1):
        m = make_model(args.algo).fit(X[tr], y[tr])
        oof[va] = m.predict(X[va])
        print(f"  kat {k}/{args.folds} bitti")
    print("\n=== Gruplu çapraz doğrulama (train+val) ===")
    acc, f1 = report(y, oof)
    print(f"Doğruluk: {acc:.3f}   Makro-F1: {f1:.3f}")
    result["confusion"] = confusion(y, oof)
    print("\n--- Koşul bazında ---")
    result.update({"mode": "cv", "cv_acc": acc, "cv_macro_f1": f1,
                   "by_condition": per_condition(used, y, oof)})
    print("\n--- Boyut bazında ---")
    result["by_size"] = per_size(used, y, oof)

    # ---------------- Test (sadece --final ile, en son) ----------------
    if args.final:
        tw = args.weather if args.test_weather is None else args.test_weather
        tb = args.blur if args.test_blur is None else args.test_blur
        test_rows = select(rows, split, "test", tw, tb, args.min_side)
        if args.negatives:
            print("UYARI: test parçası için negatif örnek üretilmez (make_negatives test'e "
                  "dokunmaz). Model sınıf 0 ile eğitildi ama sınıf 0 testte ölçülmüyor.")
        Xt, yt, _, tused = build_xy(test_rows, args.features, args.raw)
        m = make_model(args.algo).fit(X, y)
        pt = m.predict(Xt)
        print("\n=== TEST ===")
        tacc, tf1 = report(yt, pt)
        print(f"Doğruluk: {tacc:.3f}   Makro-F1: {tf1:.3f}")
        result["test_confusion"] = confusion(yt, pt)
        print("\n--- Test, koşul bazında ---")
        result.update({"test_weather": tw, "test_blur": tb, "test_acc": tacc,
                       "test_macro_f1": tf1, "test_by_condition": per_condition(tused, yt, pt)})
        print("\n--- Test, boyut bazında ---")
        result["test_by_size"] = per_size(tused, yt, pt)

    out = RESULTS_DIR / f"{tag_of(args)}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Sonuç yazıldı: {out}")


if __name__ == "__main__":
    main()
