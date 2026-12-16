# Adaptive Causal Digital Twin
Python research prototype: separate signal processing, diagnosis, stochastic health estimation, RUL, causal analysis, optimization, REST API and NiceGUI dashboard.

## Windows / VS Code
Open this folder in VS Code, then open Terminal (PowerShell). Python 3.11 or 3.12 is recommended (`py -3.12` for 3.12, see Python 3.12 check).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe pipeline.py --demo
.\.venv\Scripts\python.exe -m uvicorn main:app
```
Dashboard: http://127.0.0.1:8000/ ; API: http://127.0.0.1:8000/docs . Select `.venv` as Python interpreter in VS Code. Demo is fully synthetic and does not download datasets or train classifiers/RUL models.

## macOS
Open Terminal in this folder. Install Python 3.12 and OpenMP (XGBoost needs `libomp` on macOS) with Homebrew (https://brew.sh), then the same steps:

```bash
brew install python@3.12 libomp
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python pipeline.py --demo
.venv/bin/python -m uvicorn main:app
```
Same dashboard/API addresses; in VS Code select `.venv/bin/python` as interpreter. Recorded data: `.venv/bin/python pipeline.py`. Apple silicon (M1 or newer) recommended; current PyTorch has no Intel Mac builds, so pip installs an old torch there.

## Python 3.12 check
Run on Python 3.12.3 (Linux, pip 24.0) from a fresh clone and `.venv`, 16 Dec 2026:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q            # 49 passed
.venv/bin/python pipeline.py --demo      # models/initial_twin.pkl, models/digital_twin.pkl, results/replay.csv, results/monitoring.csv
.venv/bin/python -m uvicorn main:app     # /, /results, /docs, /api/status and /api/replay/step respond
```
pip resolved numpy 2.4.6, pandas 3.1.2, scikit-learn 1.10.0, xgboost 3.4.1, torch 2.15.0, dowhy 0.14, nicegui 4.2.0. With the IMS and FEMTO files in data/, the IMS health fit and replay, AR model, LSTM/GRU RUL (`--epochs 2`), causal experiment and NSGA-II optimization also ran. CWRU and AI4I hosts were not reachable from that machine; the full `pipeline.py --epochs 2` run with all nine downloads was checked end to end on Windows, Python 3.12.13, same package versions.

## Recorded-data experiments
Stop server (Ctrl+C), run `.\.venv\Scripts\python.exe pipeline.py` then restart. This downloads the original notebook's sources; third-party IMS/FEMTO feature files and download URLs are not independently verified. If a source fails, place the correct files in data/cwru, data/ims, data/femto, data/ai4i and run `pipeline.py --skip-download`. Full training uses CPU and can take time. Model files are created locally; never load untrusted joblib files. Use `--epochs 2` for a shorter experiment. Use `python -m pytest -q` for tests.

## Datasets
Downloaded by `data.py` into data/; each file is parsed before it is saved, and failed sources are listed together at the end.
- `cwru/97.mat`, `105.mat`, `118.mat`, `130.mat`: Case Western Reserve University Bearing Data Center (https://engineering.case.edu/bearingdatacenter); normal, 0.007 in inner race, ball and outer race (6 o'clock) faults, 0 hp. Pipeline uses the drive-end signal of `105.mat` for vibration features. `97.mat` is sampled at 48 kHz, fault files at 12 kHz (`FS` in config.py).
- `ims/test1_features.csv` to `test3_features.csv`: NASA IMS run-to-failure bearings (Center for Intelligent Maintenance Systems, University of Cincinnati; https://data.nasa.gov/dataset/ims-bearings). Per-snapshot features from https://github.com/bhavjeetsinghh/ims-bearing-label-free-early-warning. Used for health indicator, AR residuals, HMM/HSMM twin.
- `femto/femto_features.csv`: FEMTO-ST PRONOSTIA, IEEE PHM 2012 challenge. Per-snapshot features from https://github.com/bhavjeetsinghh/bearing-early-warning-transfer. Learning set, horizontal axis used for LSTM/GRU RUL.
- `ai4i/ai4i.csv`: AI4I 2020 Predictive Maintenance Dataset, UCI 601, CC BY 4.0 (https://archive.ics.uci.edu/dataset/601), extracted from the zip. Used for RF/XGBoost failure classification and SHAP.

## Design
- `data.py`: downloads with retries and parse check, `load_table`/`load_vibration` with clear errors for missing, empty or unreadable files and missing columns.
- `signals.py`: input validation (numeric, one channel, at most 20% missing, not constant, valid fs/cutoff), cleaning, zero-phase filtering, lazy windows, 11 features (spectral_energy duplicates variance, retained for compatibility).
- `diagnosis.py`: AR(5), RF, XGBoost, SHAP global importance.
- `health.py`: GMM initialization, fixed HMM, adaptive HMM, duration-aware HSMM. Classes/inheritance/polymorphism.
- `prognosis.py`: bearing-disjoint LSTM/GRU evaluation, endpoint-based RUL target, median baseline.
- `twin.py`: dataclass, composition/delegation, FIFO iterator, deep copy, `__str__` one-line health summary.
- `causal.py`: synthetic SCM, DoWhy effects/refutation, intervention ranking, counterfactuals.
- `optimization.py`: NSGA-II, constraints, weighted compromise, operator overloading.
- `api.py`: typed REST endpoints and synchronized single-process twin service.
- `frontend.py`: NiceGUI monitoring, replay, forecast, optimization, result tables.
- `pipeline.py`: offline training; `main.py`: server only.
- `tests/`: core checks; `test_edge_cases.py` for invalid signals, filter/window settings, dataset files, failed downloads (mocked, no network), twin summary, rejected RMS and API errors.

## Boundaries
Separate datasets represent different equipment; predictions are not fused into one physical asset. Recorded replay starts at the IMS training endpoint. Demo uses assumed transitions and synthetic RMS. Causal outcomes, cost, risk, repair intensity and RUL proxy are synthetic scenario assumptions, not validated industrial actions. HSMM durations are estimated heuristically. No live hardware, authentication, persistent database, MQTT or production deployment. The compact refactor preserves the primary algorithms but not every original notebook plot, export or diagnostic metric. The API keeps replay state in memory and assumes one server process; manual observations are separate from the replay cursor. No pretrained artifacts are shipped. Dependencies are unpinned; one tested set is listed under Python 3.12 check.
