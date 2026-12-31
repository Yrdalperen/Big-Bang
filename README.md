# Traffic Sign Detection in CARLA 0.9.16 Simulation

**English** | [Türkçe](README.tr.md)

Traffic sign detection and classification in the CARLA 0.9.16 simulator using only classical image processing and machine learning, **without deep learning**.

Final project for the Image Processing and Machine Learning course, Artificial Intelligence Engineering, Ostim Technical University.

## Classes

| ID | Label in code | Meaning |
|---|---|---|
| 0 | levha değil | Not a sign (a candidate that is not a traffic sign) |
| 1 | dur | Stop |
| 2 | yol_ver | Yield |
| 3 | hiz_30 | 30 km/h speed limit |
| 4 | yaya_gecidi | Pedestrian crossing |
| 5 | kasis | Speed bump |

Maps used: Town15 and Town07.

## How it works

```
Camera frame (1280x720)
  1. Detection       HSV color masks, edges, MSER, gray mask + geometric filters -> candidate boxes
  2. Gate            Cheap model (HSV + Random Forest) removes most "not a sign" candidates
  3. Features        HOG (1764) + HSV histogram (32)
  4. Classification  Random Forest (300 trees), confidence threshold 0.55
  5. NMS             Merges overlapping boxes of the same sign
```

The gate means the expensive HOG computation runs only on promising candidates.

## Results

At a threshold of 0.55, over all six weather/blur conditions:

| Metric | Validation | Test (run once) |
|---|---|---|
| F1 | 0.916 | **0.878** |
| Precision | 0.944 | **0.959** |
| Recall | 0.890 | **0.809** |

- The data is split by **sign identity**, not by frame: no physical sign appears in both training and test.
- On the test set, no matched box was assigned to the wrong sign class. Most errors are missed distant signs of about 25 px.
- Speed: about 44 ms per frame on average (95th percentile: 65 ms), 16-19 FPS live on the development machine.

## Installation (Windows)

Requirements:

- CARLA 0.9.16 with the Town07 and Town15 maps (install the AdditionalMaps package if they are missing)
- **Python 3.12** (needed for the `carla==0.9.16` package; 3.13 and later do not work)

```powershell
git clone https://github.com/Yrdalperen/Traffic-Sign-Detection-in-CARLA-9.16-Simulation.git
cd Traffic-Sign-Detection-in-CARLA-9.16-Simulation
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data and models

The dataset and the trained models are **not** in the repository because of their size.

1. Download `raw.zip` (7.9 GB, 282 sessions) from [Google Drive](https://drive.google.com/drive/folders/1Dd2YsUB-2eX2xHf8tXrHitZ9wlvSnjKC).
2. Extract it into `data/raw/`; each session folder must be directly inside `data/raw/`.
3. Build the models (CARLA is not needed):

```powershell
powershell -ExecutionPolicy Bypass -File .\experiments\scripts\run_allcond.ps1
```

The script generates the "not a sign" samples, trains the `rf_all` and `rf_gate_all` models and runs an end-to-end evaluation on the validation set. Models are saved to `experiments/models/`.

## Live detection

Start `CarlaUE4.exe`, then run this from the project root:

```powershell
.\run live --model rf_all --detector src.image_processing.detect:detect --gate rf_gate_all --gate-tau 0.7 --min-conf 0.55 --map Town15 --spawn 169
```

- `q`: quit, `s`: screenshot
- `--record demo.mp4`: saves the video to `experiments/results/live/`
- `--weather HardRainNoon`: changes the weather
- `--traffic 30`: adds other vehicles

## Reproducing the test result

```powershell
.venv\Scripts\python.exe -m src.integration.pipeline --model rf_all --detector src.image_processing.detect:detect --gate rf_gate_all --gate-tau 0.7 --min-conf 0.55 --part test --step 5 --tag test
```

Results are written to `experiments/results/pipeline/test/summary.json`. Timings depend on the computer.

## Unit tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s test -v
.venv\Scripts\python.exe -m test.test_hog
.venv\Scripts\python.exe -m test.test_shape
```

## Other commands

| Command | Description |
|---|---|
| `.\run` | Lists the commands |
| `.\run map --map Town15` | Map and spawn points |
| `.\run weather` | Weather testing tool |
| `.\run signs --all` | Traffic sign inventory |
| `.\run collect --help` | Data collection |
| `.\run coverage` | Sign coverage measurement |
| `.\run crops` | Extracts sign crops into `data/processed/` |
| `.\run demo --route experiments/configs/demo_route.json` | Cinematic demo video |

## Project structure

```
src/
  simulation/          Data collection and automatic labeling in CARLA
  image_processing/    Sign candidate detection
  feature_extraction/  HOG, HSV and shape features
  machine_learning/    SVM, Random Forest, KNN and experiments
  evaluation/          Precision, recall, F1, threshold analysis
  integration/         End-to-end pipeline, model training, live detection
  demo/                Cinematic demo video
experiments/           Configs, data split and experiment scripts
docs/                  Detailed documentation
test/                  Unit tests
```

## Limitations

- Small distant signs (about 25 px) can be missed; test recall is lowest for speed bump (0.619) and pedestrian crossing (0.758).
- In live mode, detection of the 30 sign sometimes drops between frames.
- The data was collected without traffic and has no night condition.
- The system was trained only on simulator images and has not been tested on real-world images.

## Team

| Member | Responsibility |
|---|---|
| Alperen Yardımcı (team lead) | Simulation, data, evaluation, integration |
| Kaan Bekir Aktürk | Image processing (detection) |
| Ada Nazlı Keski | Feature extraction |
| Ceren Çoban | Machine learning (classification) |

## Documentation (in Turkish)

- [Onboarding](docs/Onboarding.md)
- [Project overview](docs/Project_Overview.md)
- [Project structure](docs/Project_Structure.md)
- [Classes](docs/Dataset_Classes.md)
- [Dataset plan](docs/Dataset_Plan.md)
- [Using the dataset](docs/Dataset_Kullanim.md)
- [Processed data](docs/Processed_Data.md)
- [Detection methods](docs/Traffic_Sign_Detection_Methods.md)
- [Rationale for the candidate filters](experiments/configs/image_processing_rationale.md)
- [Feature extraction methods](docs/Feature_Extraction_Methods.md)
- [Classification experiments](docs/Classification_Experiments.md)
