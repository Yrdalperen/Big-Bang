"""
Veri indeksi ve tabela (key) bazlı bölme (machine_learning modülü)

Ne yapar?
  1) data/raw altındaki tüm oturumların etiketlerini (JSON) okuyup her levha
     kutusu için bir satırlık indeks çıkarır. Görüntüleri AÇMAZ, hızlıdır.
  2) Levhaları kalıcı kimlikleri olan `key`'e göre train / val / test olarak
     böler. Aynı fiziksel levhanın bütün kareleri ve bütün setlerdeki kopyaları
     aynı tarafa düşer (veri sızıntısı olmaz). Sınıf oranları korunur.
  3) Bölmeyi experiments/configs/split_v1.json dosyasına yazar. 21 deneyin
     hepsi AYNI dosyayı kullanır (adil karşılaştırma için).

Kullanım (proje kök klasöründen):
  .venv\\Scripts\\python.exe -m src.machine_learning.dataset_index
  .venv\\Scripts\\python.exe -m src.machine_learning.dataset_index --help

Başka koddan:
  from src.machine_learning.dataset_index import (
      build_index, load_split, select, load_crop)
  rows = build_index()
  split = load_split()
  egitim = select(rows, split, "train", weather="ClearNoon", blur=0)
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

RAW_DIR = Path("data/raw")
INDEX_FILE = Path("experiments/results/dataset_index.csv")
SPLIT_FILE = Path("experiments/configs/split_v1.json")

SINIF_ADLARI = {1: "dur", 2: "yol_ver", 3: "hiz_30", 4: "yaya_gecidi", 5: "kasis"}

FIELDS = ["session", "image", "map", "weather", "blur", "frame", "key", "cls",
          "x1", "y1", "x2", "y2", "distance", "cos", "occlusion", "speed"]


# --------------------------------------------------------------------------
# 1) İndeks
# --------------------------------------------------------------------------
def build_index(raw_dir=RAW_DIR):
    """Her levha kutusu için bir sözlük (satır) döner."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"{raw_dir} bulunamadı. Proje kök klasöründen mi çalıştırıyorsun?")

    rows = []
    for session in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        meta_file = session / "meta.json"
        labels_dir = session / "labels"
        if not meta_file.exists() or not labels_dir.exists():
            print(f"  UYARI: {session.name} atlandı (meta.json ya da labels yok)")
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

        for label_file in sorted(labels_dir.glob("*.json")):
            label = json.loads(label_file.read_text(encoding="utf-8"))
            for s in label.get("signs", []):
                x1, y1, x2, y2 = s["box"]
                rows.append({
                    "session": session.name,
                    "image": f"{session.name}/rgb/{label_file.stem}.jpg",
                    "map": meta.get("map"),
                    "weather": meta.get("weather"),
                    "blur": float(meta.get("motion_blur", 0)),
                    "frame": label.get("frame"),
                    "key": s["key"],
                    "cls": int(s["cls"]),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "distance": s.get("distance"),
                    "cos": s.get("cos"),
                    "occlusion": s.get("occlusion"),
                    "speed": label.get("speed"),
                })
    return rows


def save_index(rows, path=INDEX_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------
# 2) Tabela (key) bazlı bölme
# --------------------------------------------------------------------------
def make_split(rows, seed=42, test_size=0.20, val_size=0.15):
    """key -> 'train' | 'val' | 'test' sözlüğü üretir.

    Bölme kareler üzerinde değil, fiziksel levhalar (key) üzerinde yapılır.
    Her sınıf, üç parçaya da yaklaşık aynı oranda dağıtılır (stratify).
    """
    from sklearn.model_selection import train_test_split

    key_cls = {}
    for r in rows:
        if key_cls.setdefault(r["key"], r["cls"]) != r["cls"]:
            raise ValueError(f"Aynı key iki farklı sınıfta: {r['key']}")

    keys = sorted(key_cls)
    labels = [key_cls[k] for k in keys]
    try:
        k_trval, k_test, l_trval, _ = train_test_split(
            keys, labels, test_size=test_size, stratify=labels, random_state=seed)
        k_train, k_val = train_test_split(
            k_trval, test_size=val_size / (1 - test_size),
            stratify=l_trval, random_state=seed)
    except ValueError as e:
        raise ValueError(
            "Bölme yapılamadı: bir sınıfta çok az levha (key) var. "
            f"Sınıf başına levha sayısı: {dict(Counter(labels))}. Orijinal hata: {e}"
        ) from e

    split = {k: "train" for k in k_train}
    split.update({k: "val" for k in k_val})
    split.update({k: "test" for k in k_test})
    return split


def extend_split(rows, split, seed=42, test_size=0.20, val_size=0.15):
    """Var olan bölmeyi KORUYARAK sadece yeni levhaları (key) ekler.

    Eski levhaların ataması asla değişmez (arkadaşların eski ölçümleri bozulmasın).
    Yeni levhalar sınıf bazında karıştırılıp test/val/train'e yaklaşık aynı
    oranlarla dağıtılır. (Önceki sınıf oranlarına bakıp telafi etmez; basit tutuldu.)
    """
    import random

    key_cls = {}
    for r in rows:
        if key_cls.setdefault(r["key"], r["cls"]) != r["cls"]:
            raise ValueError(f"Aynı key iki farklı sınıfta: {r['key']}")

    yeni = sorted(k for k in key_cls if k not in split)
    rng = random.Random(seed)
    out = dict(split)
    for cls in sorted({key_cls[k] for k in yeni}):
        ks = [k for k in yeni if key_cls[k] == cls]
        rng.shuffle(ks)
        n_test = round(len(ks) * test_size)
        n_val = round(len(ks) * val_size)
        for i, k in enumerate(ks):
            out[k] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return out


def save_split(split, path=SPLIT_FILE, seed=42, version=1):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": version, "seed": seed, "n_keys": len(split), "keys": split}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_split(path=SPLIT_FILE):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["keys"]


def check_no_leak(rows, split):
    """Bir key'in iki farklı parçaya düşmediğini ve her key'in bölmede olduğunu doğrular."""
    parts = defaultdict(set)
    eksik = set()
    for r in rows:
        if r["key"] not in split:
            eksik.add(r["key"])
        else:
            parts[r["key"]].add(split[r["key"]])
    assert all(len(v) == 1 for v in parts.values()), "Sızıntı: bir key birden fazla parçada!"
    return eksik  # bölme dosyasında olmayan (yeni) key'ler


# --------------------------------------------------------------------------
# 3) Seçme ve kırpım okuma
# --------------------------------------------------------------------------
def select(rows, split, part, weather=None, blur=None, min_side=None):
    """Bir parçaya ('train'/'val'/'test') ait satırları süzer.

    weather: örn. "ClearNoon" ya da ["ClearNoon", "CloudyNoon"]
    blur   : örn. 0 ya da 0.45
    min_side: kutunun kısa kenarı bundan küçük olanları at (piksel)
    """
    if isinstance(weather, str):
        weather = [weather]
    out = []
    for r in rows:
        if split.get(r["key"]) != part:
            continue
        if weather is not None and r["weather"] not in weather:
            continue
        if blur is not None and abs(r["blur"] - float(blur)) > 1e-9:
            continue
        if min_side is not None and min(r["x2"] - r["x1"], r["y2"] - r["y1"]) < min_side:
            continue
        out.append(r)
    return out


def load_crop(row, raw_dir=RAW_DIR):
    """Satırdaki levha kırpımını (BGR numpy dizisi) döner; okunamazsa None.

    Kutu görüntü dışına taşıyorsa sınırlara kırpılır (negatif indeks sessizce
    yanlış kırpım üretmesin diye).
    """
    import cv2  # sadece kırpım okurken gerekir

    img = cv2.imread(str(Path(raw_dir) / row["image"]))
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1 = max(0, int(row["x1"])), max(0, int(row["y1"]))
    x2, y2 = min(w, int(row["x2"])), min(h, int(row["y2"]))
    if x2 <= x1 or y2 <= y1:
        return None
    return img[y1:y2, x1:x2]


def load_negatives(paths, parts, weather=None, blur=None, min_side=None):
    """make_negatives çıktısı CSV'lerden sınıf 0 ("levha değil") satırlarını okur.

    parts   : ["train"], ["val"] ya da ["train", "val"] (test negatifi üretilmez)
    weather : örn. "ClearNoon" ya da ["ClearNoon", "CloudyNoon"]  (None: hepsi)
    blur    : örn. 0 ya da 0.45                                    (None: hepsi)
    min_side: kutunun kısa kenarı bundan küçük olanları at (piksel)

    Dönen satırlar select()'in döndürdükleriyle aynı alanlara sahiptir (cls = 0,
    key = "bg@<oturum>"), yani load_crop / build_xy bunları doğrudan okuyabilir.
    Aynı oturumun negatifleri aynı key'i taşır. NOT: aynı rotanın farklı hava
    varyantları ayrı oturumdur ve aynı arka planı gösterir; levha-gruplu CV'de
    bunların aynı katta kalması için regroup_by_route() kullan.
    """
    if isinstance(weather, str):
        weather = [weather]
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["part"] not in parts:
                    continue
                if weather and r["weather"] not in weather:
                    continue
                r["blur"] = float(r["blur"])
                if blur is not None and abs(r["blur"] - float(blur)) > 1e-9:
                    continue
                for k in ("x1", "y1", "x2", "y2", "cls"):
                    r[k] = int(r[k])
                if min_side is not None and min(r["x2"] - r["x1"], r["y2"] - r["y1"]) < min_side:
                    continue
                rows.append(r)
    return rows


# --------------------------------------------------------------------------
# Negatifler için rota bazlı gruplama (arka plan sızıntısını önler)
# --------------------------------------------------------------------------
_ROUTE_CACHE = {}


def route_of(session, raw_dir=RAW_DIR):
    """Oturumun rota kimliği: "<harita>_<spawn>" (oturumun meta.json'undan).

    Aynı rotanın bütün hava/blur varyantları aynı kimliği alır (örn. "Town07_18").
    Spawn numarası haritaya özgü olduğu için haritayı da kimliğe katıyoruz.
    """
    k = (str(raw_dir), session)
    if k not in _ROUTE_CACHE:
        meta = json.loads((Path(raw_dir) / session / "meta.json").read_text(encoding="utf-8"))
        _ROUTE_CACHE[k] = f"{meta.get('map')}_{meta.get('spawn')}"
    return _ROUTE_CACHE[k]


def regroup_by_route(rows, raw_dir=RAW_DIR):
    """Negatif satırların key'ini "bg@<harita>_<spawn>" yapar (satırları yerinde değiştirir).

    Böylece bir rotanın bütün hava varyantlarındaki negatifler çapraz doğrulamada
    aynı katta kalır; model test ettiği arka planı eğitimde görmüş olmaz.
    """
    for r in rows:
        r["key"] = f"bg@{route_of(r['session'], raw_dir)}"
    return rows


# --------------------------------------------------------------------------
# Komut satırı
# --------------------------------------------------------------------------
def print_summary(rows, split):
    print(f"\nToplam kutu: {len(rows)}   Benzersiz levha (key): {len(split)}")
    print(f"{'sınıf':14s}" + "".join(f"{p:>14s}" for p in ("train", "val", "test")))
    for cls in sorted(SINIF_ADLARI):
        satir = f"{cls} {SINIF_ADLARI[cls]:12s}"
        for part in ("train", "val", "test"):
            n_key = len({r["key"] for r in rows if r["cls"] == cls and split.get(r["key"]) == part})
            n_box = sum(1 for r in rows if r["cls"] == cls and split.get(r["key"]) == part)
            satir += f"{f'{n_key} levha/{n_box}':>14s}"
        print(satir)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Veri indeksi ve key bazlı bölme")
    parser.add_argument("--raw", default=str(RAW_DIR))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-file", default=str(SPLIT_FILE))
    parser.add_argument("--new-split", action="store_true",
                        help="Var olan bölme dosyasını YOK SAY ve yenisini yaz (dikkat: ekibin ortak bölmesi değişir)")
    parser.add_argument("--extend", action="store_true",
                        help="Var olan bölmeyi koru, sadece yeni levhaları ekle ve dosyayı güncelle (version 2)")
    args = parser.parse_args(argv)

    print("Etiketler okunuyor...")
    rows = build_index(args.raw)
    if not rows:
        raise SystemExit("Hiç levha kutusu bulunamadı.")
    save_index(rows)
    print(f"İndeks yazıldı: {INDEX_FILE} ({len(rows)} kutu)")

    split_path = Path(args.split_file)
    if split_path.exists() and not args.new_split:
        split = load_split(split_path)
        print(f"Var olan bölme kullanılıyor: {split_path}")
        yeni = check_no_leak(rows, split)
        if yeni and args.extend:
            split = extend_split(rows, split, seed=args.seed)
            save_split(split, split_path, seed=args.seed, version=2)
            check_no_leak(rows, split)
            print(f"Bölme genişletildi: {len(yeni)} yeni levha eklendi, eskilerin ataması değişmedi.")
        elif yeni:
            print(f"UYARI: Bölmede olmayan {len(yeni)} yeni levha var. "
                  "Eklemek için --extend ile tekrar çalıştır.")
    else:
        split = make_split(rows, seed=args.seed)
        save_split(split, split_path, seed=args.seed)
        check_no_leak(rows, split)
        print(f"Yeni bölme yazıldı: {split_path}")

    print_summary(rows, split)


if __name__ == "__main__":
    main()
