# Big-Bang

CARLA 0.9.16 ile otonom sürüş denemeleri.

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
2. `python main.py`

## Dökümantasyon
- [Project Overview](docs/PROJECT_OVERVIEW.md)
