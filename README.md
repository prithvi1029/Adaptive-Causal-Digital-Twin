# Adaptive Causal Digital Twin
Python research prototype: separate signal processing, diagnosis, stochastic health estimation, RUL, causal analysis, optimization, REST API and NiceGUI dashboard.

## Windows / VS Code
Open this folder in VS Code, then open Terminal (PowerShell). Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe pipeline.py --demo
.\.venv\Scripts\python.exe -m uvicorn main:app
```
Dashboard: http://127.0.0.1:8000/ ; API: http://127.0.0.1:8000/docs . Select `.venv` as Python interpreter in VS Code. Demo is fully synthetic and does not download datasets or train classifiers/RUL models.

## Recorded-data experiments
Stop server (Ctrl+C), run `.\.venv\Scripts\python.exe pipeline.py` then restart. This downloads the original notebook's sources; third-party IMS/FEMTO feature files and download URLs are not independently verified. If a source fails, place the correct files in data/cwru, data/ims, data/femto, data/ai4i and run `pipeline.py --skip-download`. Full training uses CPU and can take time. Model files are created locally; never load untrusted joblib files. Use `--epochs 2` for a shorter experiment. Use `python -m pytest -q` for tests.

## Design
- `signals.py`: cleaning, zero-phase filtering, lazy windows, 11 features (spectral_energy duplicates variance, retained for compatibility).
- `diagnosis.py`: AR(5), RF, XGBoost, SHAP global importance.
- `health.py`: GMM initialization, fixed HMM, adaptive HMM, duration-aware HSMM. Classes/inheritance/polymorphism.
- `prognosis.py`: bearing-disjoint LSTM/GRU evaluation, endpoint-based RUL target, median baseline.
- `twin.py`: dataclass, composition/delegation, FIFO iterator, deep copy.
- `causal.py`: synthetic SCM, DoWhy effects/refutation, intervention ranking, counterfactuals.
- `optimization.py`: NSGA-II, constraints, weighted compromise, operator overloading.
- `api.py`: typed REST endpoints and synchronized single-process twin service.
- `frontend.py`: NiceGUI monitoring, replay, forecast, optimization, result tables.
- `pipeline.py`: offline training; `main.py`: server only.

## Boundaries
Separate datasets represent different equipment; predictions are not fused into one physical asset. Recorded replay starts at the IMS training endpoint. Demo uses assumed transitions and synthetic RMS. Causal outcomes, cost, risk, repair intensity and RUL proxy are synthetic scenario assumptions, not validated industrial actions. HSMM durations are estimated heuristically. No live hardware, authentication, persistent database, MQTT or production deployment. The compact refactor preserves the primary algorithms but not every original notebook plot, export or diagnostic metric. The API keeps replay state in memory and assumes one server process; manual observations are separate from the replay cursor. No pretrained artifacts are shipped. Dependencies are unpinned; full dependency integration has not been verified.
