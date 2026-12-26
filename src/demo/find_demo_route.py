"""Demo için en iyi rotayı kayıtlı veriden seçer (CARLA gerekmez).

Fikir: Veri toplarken her başlangıç noktasından (spawn) otopilotla ~50 sn sürdük ve her
karede hangi levhanın ne büyüklükte göründüğünü etiketledik. Demonun 3. sahnesi de aynı
noktadan, aynı tohumla (seed) otopilotla sürüyor. Yani "bu rotada hangi levhalar, ne zaman,
ne büyüklükte görünüyor?" sorusunun cevabı zaten diskte.

Puanlama (önem sırasıyla):
  1) kaç FARKLI sınıf görünüyor   (demoda 5 sınıfın hepsini göstermek istiyoruz)
  2) kaç farklı levha görünüyor    (aynı levha 10 karede görünse de 1 sayılır)
  3) toplam görünme sayısı         (levhalar ekranda ne kadar uzun kalıyor)
Sadece yeterince büyük görünenler sayılır (--min-px): videoda seçilemeyen küçük levha işe yaramaz.

Kullanım (repo kökünden):
  .venv\\Scripts\\python.exe -m src.demo.find_demo_route
  .venv\\Scripts\\python.exe -m src.demo.find_demo_route --window 60 --min-px 40 --detail 5
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.machine_learning.dataset_index import SINIF_ADLARI

RAW_DIR = Path("data/raw")
TICK_SEC = 0.05            # veri toplamadaki simülasyon adımı (collect_data)


def short_side(box):
    x1, y1, x2, y2 = box
    return min(x2 - x1, y2 - y1)


def scan_session(session_dir, window, min_px):
    """Bir oturumdaki görünmeleri toplar. Dönüş: {levha key: [(saniye, sınıf, piksel), ...]}"""
    seen = defaultdict(list)
    for f in sorted((session_dir / "labels").glob("*.json")):
        label = json.loads(f.read_text(encoding="utf-8"))
        t = label["step"] * TICK_SEC                  # sürüşün kaçıncı saniyesi
        if t > window:
            break                                     # dosyalar zaman sırasında
        for s in label["signs"]:
            px = short_side(s["box"])
            if px >= min_px:
                seen[s["key"]].append((t, s["cls"], px))
    return seen


def summarize(seen):
    """Puan için sayılar: (farklı sınıf, farklı levha, toplam görünme)."""
    classes = {obs[0][1] for obs in seen.values()}
    return len(classes), len(seen), sum(len(obs) for obs in seen.values())


def main(argv=None):
    p = argparse.ArgumentParser(description="Demo için rota seçici (kayıtlı veriden)")
    p.add_argument("--map", default="Town15")
    p.add_argument("--weather", default="ClearNoon", help="hangi setin oturumlarına bakılsın (rota aynı)")
    p.add_argument("--blur", type=float, default=0.0)
    p.add_argument("--window", type=float, default=60, help="sürüşün ilk kaç saniyesine bakılsın")
    p.add_argument("--min-px", type=float, default=30, help="levhanın kısa kenarı en az kaç piksel olsun")
    p.add_argument("--top", type=int, default=10, help="tabloda kaç rota gösterilsin")
    p.add_argument("--detail", type=int, default=3, help="kaç rotanın zaman çizelgesi gösterilsin")
    p.add_argument("--raw", default=str(RAW_DIR))
    args = p.parse_args(argv)

    results = []                                      # (puan, spawn, oturum adı, görünmeler)
    for d in sorted(Path(args.raw).iterdir()):
        meta_file = d / "meta.json"
        if not meta_file.exists():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if (meta["map"] != args.map or meta["weather"] != args.weather
                or abs(meta["motion_blur"] - args.blur) > 1e-6):
            continue
        seen = scan_session(d, args.window, args.min_px)
        results.append((summarize(seen), meta["spawn"], d.name, seen))

    if not results:
        raise SystemExit(f"{args.raw} içinde {args.map} / {args.weather} / b{args.blur} oturumu yok")
    results.sort(key=lambda r: r[0], reverse=True)    # demetler sırayla karşılaştırılır: önce sınıf, sonra levha...

    print(f"{len(results)} rota tarandı · ilk {args.window:.0f} sn · levha ≥ {args.min_px:.0f} px\n")
    print(f"{'spawn':>5}  {'sınıf':>5}  {'levha':>5}  {'görünme':>7}  sınıflar")
    for (n_cls, n_sign, n_obs), spawn, _, seen in results[:args.top]:
        names = sorted({SINIF_ADLARI[obs[0][1]] for obs in seen.values()})
        print(f"{spawn:>5}  {n_cls:>5}  {n_sign:>5}  {n_obs:>7}  {', '.join(names)}")

    # En iyi birkaç rotanın zaman çizelgesi: hangi levha, sürüşün kaçıncı saniyesinde, ne büyüklükte
    for (n_cls, n_sign, _), spawn, name, seen in results[:args.detail]:
        print(f"\n--- spawn {spawn}  ({name})")
        for obs in sorted(seen.values(), key=lambda o: o[0][0]):   # ilk görünme zamanına göre
            t0, t1 = obs[0][0], obs[-1][0]
            cls = SINIF_ADLARI[obs[0][1]]
            print(f"  {t0:5.1f} – {t1:5.1f} sn   {cls:12s}  en büyük {max(o[2] for o in obs):3.0f} px")


if __name__ == "__main__":
    main()