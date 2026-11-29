# Big-Bang

CARLA 0.9.16 simülatöründe klasik görüntü işleme ve makine öğrenmesiyle trafik levhası tespit ve tanıma.

## Gereksinimler
- CARLA 0.9.16 sunucusu (CarlaUE4.exe)
- **Python 3.12** — `carla==0.9.16` paketi yalnızca bu sürüm için var (3.13+ çalışmaz)

## Kurulum (Windows)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma
1. `CarlaUE4.exe`'yi başlat, harita yüklenene kadar bekle.
2. Sanal ortamı aktif et: `.venv\Scripts\Activate.ps1` (satır başında `(.venv)` görünmeli)
3. Proje kök klasöründen bir komut çalıştır:
   - `python main.py` → komut listesini gösterir
   - `python main.py map --map Town10HD` → harita görüntüleyici
   - `python main.py weather` → hava durumu test aracı
   - `python main.py signs --all` → levha envanteri


## Dökümantasyon
- [Project Overview](docs/Project_Overview.md)
- [Project Structure](docs/Project_Structure.md)
