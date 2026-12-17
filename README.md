# Adaptive Causal Digital Twin

## Intelligent Equipment Health Monitoring, Predictive Maintenance and Prescriptive Analytics

**Course:** Engineering Programming: Python (AAI/CPE/EE 551)  
**Institution:** Stevens Institute of Technology  
**Semester:** Fall 2026  
**Team:** [Abhishek Prithvi Teja Angadala](https://github.com/prithvi1029), [Viraj Bhingradiya](https://github.com/virajbhingradiya)  


---

## 1. Project Overview

Unexpected equipment failures can result in production interruptions,
increased maintenance expenditure, reduced equipment availability,
and operational inefficiencies.

The Adaptive Causal Digital Twin is a modular Python research prototype
that integrates industrial signal processing, machine learning,
stochastic health estimation, remaining useful life prediction,
causal inference, and multi-objective maintenance optimization.

The application allows users to examine equipment observations,
evaluate health conditions, compare predictive models, and explore
hypothetical maintenance strategies through an interactive dashboard
and REST API.

The project combines experimentally evaluated predictive models
with simulation-based causal and prescriptive analytics.

### Intended Users

- Industrial maintenance engineers
- Equipment reliability engineers
- Asset management professionals
- Manufacturing analytics teams
- Researchers and students studying predictive maintenance

### Project Objectives

1. Process industrial vibration signals and extract informative features.
2. Detect equipment failure using machine learning classifiers.
3. Explain classification predictions using SHAP.
4. Estimate equipment health using stochastic models.
5. Predict equipment remaining useful life using recurrent neural networks.
6. Evaluate hypothetical maintenance interventions through causal modelling.
7. Identify constrained maintenance alternatives using multi-objective optimization.
8. Provide an interactive digital twin dashboard and REST API.

---

## 2. Main Functionalities

| Component | Methodology | Functionality |
|---|---|---|
| Data acquisition | Requests, Pandas, SciPy | Download and validate industrial datasets |
| Signal processing | Butterworth filter, FFT | Clean and process vibration measurements |
| Feature engineering | RMS, kurtosis, skewness, spectral features | Construct equipment condition indicators |
| Time-series analysis | Autoregressive modelling | Estimate vibration predictions and residuals |
| Fault diagnosis | Random Forest, XGBoost | Predict machine failure |
| Explainable AI | SHAP | Explain model predictions |
| Health estimation | Gaussian Mixture Model, Fixed HMM | Estimate latent equipment health regimes |
| Adaptive modelling | Adaptive HMM | Update stochastic model parameters |
| Duration modelling | HSMM | Model health-state persistence |
| Prognosis | LSTM, GRU | Predict remaining useful life |
| Causal inference | Structural Causal Model, DoWhy | Estimate simulated intervention effects |
| Counterfactual analysis | Hypothetical maintenance scenarios | Compare alternative outcomes |
| Optimization | NSGA-II | Optimize cost, downtime and RUL proxy |
| Digital twin | Probabilistic state estimation | Maintain evolving equipment condition |
| Backend | FastAPI | Expose analytical functionalities |
| Frontend | NiceGUI, Plotly | Interactive equipment monitoring |

---

## 3. System Architecture

```mermaid
flowchart TD

    A[CWRU Vibration Signals] --> B[Signal Processing]
    B --> C[Feature Extraction]

    D[AI4I Dataset] --> E[Random Forest and XGBoost]
    E --> F[SHAP Explainability]

    G[NASA IMS Dataset] --> H[AR Residual Analysis]
    G --> I[Stochastic Health Models]

    I --> I1[Fixed HMM]
    I --> I2[Adaptive HMM]
    I --> I3[HSMM]

    I1 --> J[Digital Twin]
    I2 --> J
    I3 --> J

    K[FEMTO Bearing Dataset] --> L[LSTM and GRU RUL Prediction]

    M[Synthetic Structural Causal Model] --> N[Causal Effects]
    M --> O[Counterfactual Analysis]

    J --> P[NSGA-II Maintenance Optimization]
    N --> P
    O --> P

    C --> Q[Experimental Results]
    F --> Q
    H --> Q
    L --> Q
    N --> Q
    O --> Q
    P --> Q

    J --> R[FastAPI Backend]
    P --> R
    Q --> R

    R --> S[NiceGUI Dashboard]
```

### Architecture Description

The project separates analytical tasks into independent Python modules.

The NASA IMS dataset provides the health observations used by the
digital twin replay service. AI4I is used for classification, FEMTO
for RUL experiments, and CWRU for vibration feature extraction.

These datasets represent separate equipment experiments and are
not synchronized measurements from a single physical asset.

The maintenance optimizer combines the current adaptive health-state
belief with illustrative causal intervention equations.

---

## 4. Repository Structure

```text
Adaptive-Causal-Digital-Twin/
│
├── main.ipynb
├── main.py
├── pipeline.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── digital_twin/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── signals.py
│   ├── diagnosis.py
│   ├── health.py
│   ├── prognosis.py
│   ├── causal.py
│   ├── optimization.py
│   ├── twin.py
│   ├── api.py
│   └── frontend.py
│
├── tests/
│   ├── test_core.py
│   └── test_edge_cases.py
│
├── data/
├── models/
└── results/
```

### Module Description

| File | Responsibility |
|---|---|
| `main.ipynb` | Jupyter experimental notebook |
| `main.py` | FastAPI and NiceGUI application entry point |
| `pipeline.py` | Complete experiment orchestration |
| `config.py` | Configuration parameters and directory paths |
| `data.py` | Dataset acquisition, loading and validation |
| `signals.py` | Vibration filtering, segmentation and features |
| `diagnosis.py` | AR modelling, classification and SHAP |
| `health.py` | Fixed HMM, Adaptive HMM and HSMM |
| `prognosis.py` | LSTM and GRU RUL experiments |
| `causal.py` | Synthetic causal inference and counterfactuals |
| `optimization.py` | NSGA-II maintenance optimization |
| `twin.py` | Equipment representation and digital twin state |
| `api.py` | REST API and digital twin service |
| `frontend.py` | Monitoring and experimental results dashboard |
| `test_core.py` | Core functional testing |
| `test_edge_cases.py` | Input validation and exception testing |

The `data`, `models` and `results` directories are populated locally
during execution. Pretrained model artifacts are not required for
the synthetic demonstration.

---

## 5. Technology Stack

| Category | Libraries |
|---|---|
| Numerical computing | NumPy, Pandas, SciPy |
| Statistical modelling | Statsmodels |
| Machine learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Stochastic modelling | hmmlearn |
| Deep learning | PyTorch |
| Causal inference | DoWhy, NetworkX |
| Optimization | Pymoo |
| Data acquisition | Requests |
| Serialization | Joblib |
| Visualization | Matplotlib, Plotly |
| Backend | FastAPI, Uvicorn |
| Frontend | NiceGUI |
| Testing | Pytest, HTTPX |
| Development | VS Code, Jupyter Notebook |

The project uses Python 3.12.

Runtime dependencies are listed in `requirements.txt`. Jupyter
dependencies are installed separately as described below.

---

## 6. Installation

### 6.1 Prerequisites

- Python 3.12
- Git
- Visual Studio Code
- Python extension for VS Code
- Jupyter extension for VS Code
- Internet connection for package and dataset downloads

### 6.2 Clone the Repository

```bash
git clone https://github.com/prithvi1029/Adaptive-Causal-Digital-Twin.git
cd Adaptive-Causal-Digital-Twin
code .
```

### 6.3 Windows Installation

Open PowerShell inside VS Code.

Create a Python 3.12 virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install notebook dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install notebook ipykernel nbconvert
```

Verify Python and dependency compatibility:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
```

Select the following interpreter in VS Code:

```text
.venv\Scripts\python.exe
```

Use:

```text
Ctrl + Shift + P
Python: Select Interpreter
```

### 6.4 macOS Installation

If Python 3.12 and OpenMP are not installed, use Homebrew:

```bash
brew install python@3.12 libomp
```

Create the virtual environment:

```bash
python3.12 -m venv .venv
```

Install the dependencies:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install notebook ipykernel nbconvert
```

Verify the environment:

```bash
.venv/bin/python --version
.venv/bin/python -m pip check
```

Select `.venv/bin/python` as the VS Code interpreter.

The macOS instructions have not been independently verified for
the final repository version. Library availability can depend
on the processor architecture.

---

## 7. Running the Project

The project provides two execution modes:

| Mode | Purpose |
|---|---|
| Recorded-data experiment | Complete model training and experimental evaluation |
| Synthetic demonstration | Quick dashboard demonstration without external datasets |

Run commands from the repository root.

### 7.1 Recommended: Complete Recorded-Data Experiment

Windows:

```powershell
.\.venv\Scripts\python.exe pipeline.py --epochs 2
```

macOS:

```bash
.venv/bin/python pipeline.py --epochs 2
```

The pipeline downloads missing datasets, performs model training,
constructs the digital twin, evaluates maintenance scenarios and
generates experimental result files.

The reduced two-epoch setting provides a shorter RUL training
experiment.

To use the default ten training epochs:

```powershell
.\.venv\Scripts\python.exe pipeline.py
```

### 7.2 Run with Previously Downloaded Datasets

Windows:

```powershell
.\.venv\Scripts\python.exe pipeline.py --skip-download --epochs 2
```

macOS:

```bash
.venv/bin/python pipeline.py --skip-download --epochs 2
```

The `--skip-download` argument skips dataset acquisition only.
All subsequent analytical stages are executed normally.

Both recorded-data execution modes retain the synthetic causal
experiments and illustrative maintenance intervention equations.

### 7.3 Optional Synthetic Demonstration

Windows:

```powershell
.\.venv\Scripts\python.exe pipeline.py --demo
```

macOS:

```bash
.venv/bin/python pipeline.py --demo
```

This mode generates synthetic RMS observations and assumed
stochastic model parameters.

It does not download external datasets or train the fault
classification and RUL models.

Running the demonstration after recorded-data training can
overwrite existing digital twin and replay artifacts.

### 7.4 Launch the Integrated Application

Windows:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8001
```

macOS:

```bash
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

Open the application in a web browser:

| Interface | URL |
|---|---|
| Monitoring dashboard | http://127.0.0.1:8001/ |
| Experimental results | http://127.0.0.1:8001/results |
| Swagger REST API | http://127.0.0.1:8001/docs |
| Equipment status | http://127.0.0.1:8001/api/status |
| Health forecasting | http://127.0.0.1:8001/api/health/forecast |

Keep the server terminal running while using the application.

Use `Ctrl+C` to stop the server.

If port 8001 is occupied, change the launch argument to
`--port 8002` and update the browser URL accordingly.

---

## 8. Main Jupyter Notebook

The `main.ipynb` notebook contains the project's experimental
analysis and visualizations.

Register the Python 3.12 environment as a Jupyter kernel.

Windows:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name digital-twin-312 --display-name "Digital Twin Python 3.12"
```

macOS:

```bash
.venv/bin/python -m ipykernel install --user --name digital-twin-312 --display-name "Digital Twin Python 3.12"
```

Open the notebook:

```bash
code main.ipynb
```

1. Select the `Digital Twin Python 3.12` kernel.
2. Review the dataset requirements.
3. Restart the kernel.
4. Execute all notebook cells sequentially.
5. Inspect numerical results, figures and execution errors.

### Notebook Execution Verification

Windows:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute main.ipynb --ExecutePreprocessor.kernel_name=digital-twin-312 --ExecutePreprocessor.timeout=1800 --output main.executed.ipynb
```

macOS:

```bash
.venv/bin/python -m jupyter nbconvert --to notebook --execute main.ipynb --ExecutePreprocessor.kernel_name=digital-twin-312 --ExecutePreprocessor.timeout=1800 --output main.executed.ipynb
```

### Current Notebook Status

The notebook currently contains standalone experimental implementations.
Integration with the supporting Python modules and successful complete
execution from a fresh kernel remain to be verified.

The modular pipeline and application entry point provide a separate
execution path. Successful pipeline execution does not establish
successful notebook execution.

---

## 9. Dataset Sources

The project uses four public datasets for different analytical tasks.

| Dataset | Dataset type | Application |
|---|---|---|
| CWRU | Experimental bearing vibration measurements | Signal processing and feature extraction |
| NASA IMS | Experimental bearing run-to-failure measurements | AR, stochastic health estimation and replay |
| FEMTO-ST | Experimental bearing degradation measurements | LSTM and GRU remaining useful life prediction |
| AI4I 2020 | Public synthetic predictive maintenance dataset | Failure classification and SHAP |
| Project-generated SCM | Synthetic causal observations | Intervention effects and counterfactual analysis |

### 9.1 CWRU Bearing Dataset

Source:

https://engineering.case.edu/bearingdatacenter

Local files:

```text
data/cwru/97.mat
data/cwru/105.mat
data/cwru/118.mat
data/cwru/130.mat
```

The modular pipeline uses the drive-end vibration signal from
`105.mat`.

Different CWRU recordings may have different sampling frequencies.
The processing configuration uses 12 kHz for the selected fault
measurement.

### 9.2 NASA IMS Bearing Dataset

Original dataset source:

https://data.nasa.gov/dataset/ims-bearings

Processed feature repository:

https://github.com/bhavjeetsinghh/ims-bearing-label-free-early-warning

Local files:

```text
data/ims/test1_features.csv
data/ims/test2_features.csv
data/ims/test3_features.csv
```

Used for vibration health indicators, autoregressive analysis,
stochastic health models and recorded-data replay.

### 9.3 FEMTO-ST PRONOSTIA Dataset

Original source: IEEE PHM 2012 Data Challenge.

Processed feature repository:

https://github.com/bhavjeetsinghh/bearing-early-warning-transfer

Local file:

```text
data/femto/femto_features.csv
```

Used for bearing-disjoint LSTM and GRU RUL experiments.

### 9.4 AI4I Predictive Maintenance Dataset

Source:

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Local file:

```text
data/ai4i/ai4i.csv
```

Used for Random Forest, XGBoost and SHAP experiments.

The AI4I dataset is synthetic and should not be described as
measurements collected directly from industrial machinery.

### 9.5 Dataset Provenance and Synthetic Data

The IMS and FEMTO files used by the program are third-party
processed features rather than original raw measurement archives.

Relevant source permissions and redistribution conditions must
be verified before redistribution.

The project's causal experiment generates 10,000 synthetic
observations using explicit structural causal equations.

The optional demonstration generates synthetic RMS observations
using a seeded numerical random number generator.

Synthetic intervention outcomes are not experimentally measured
maintenance effects.

---

## 10. Methodology

### 10.1 Signal Processing and Feature Extraction

Industrial vibration signals undergo:

1. Numerical input validation.
2. Missing-value interpolation.
3. Low-pass Butterworth filtering.
4. Overlapping window segmentation.
5. Statistical and frequency-related feature extraction.

Feature measurements include RMS, mean, variance, standard
deviation, kurtosis, skewness, crest factor and related
vibration characteristics.

The `spectral_energy` feature represents centered signal energy
equivalent to variance in the existing implementation.

### 10.2 Fault Diagnosis

Random Forest and XGBoost classifiers estimate machine failure
using operating variables from the AI4I dataset.

Important inputs include:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Classification performance is evaluated using accuracy,
precision, recall and F1-score.

### 10.3 Explainable AI

SHAP is used to quantify feature contributions to classification
predictions.

Global mean absolute SHAP values identify the most influential
variables within the trained prediction model.

SHAP feature importance should not be interpreted as evidence
of physical causality.

### 10.4 Stochastic Health Estimation

Three stochastic approaches are implemented:

| Model | Description |
|---|---|
| Fixed HMM | Health-state estimation with fixed parameters |
| Adaptive HMM | Health estimation with parameter adaptation |
| HSMM | Health estimation with explicit state-duration modelling |

The digital twin maintains health-state probabilities, severity,
uncertainty, observation history and health forecasts.

### 10.5 Remaining Useful Life Prediction

LSTM and GRU recurrent neural networks estimate the remaining
time to the recorded endpoint of bearing trajectories.

A median baseline is included for comparative evaluation.

The evaluation separates bearing identities between training
and testing.

### 10.6 Causal Inference

A synthetic Structural Causal Model represents relationships
among operating load, lubrication, temperature, degradation,
maintenance actions and failure probability.

DoWhy is used to estimate intervention effects and perform
selected causal refutation experiments.

The causal coefficients are illustrative assumptions rather
than empirically validated maintenance effects.

### 10.7 Maintenance Optimization

NSGA-II evaluates three intervention variables:

| Decision variable | Allowed range |
|---|---|
| Repair intensity | 0 to 1 |
| Load reduction | 0 to 0.5 |
| Lubrication improvement | 0 to 1 |

Optimization objectives:

1. Minimize expected total cost.
2. Minimize expected downtime.
3. Maximize remaining useful life proxy.

Constraints:

- Direct maintenance cost must not exceed 30 cost units.
- Simulated failure probability must not exceed 0.35.

Candidate Pareto solutions are normalized and ranked using
a weighted compromise score:

| Objective | Weight |
|---|---:|
| Total cost | 0.40 |
| Downtime | 0.30 |
| RUL proxy | 0.30 |

The optimizer uses a synthetic degradation-based RUL proxy,
not the direct output of the trained GRU model.

---

## 11. Experimental Results

The following results were obtained from previously exported
experiments supplied on December 16, 2026.

The RUL experiment used two training epochs. These results have
not been independently replicated on the final documentation revision.

### 11.1 Failure Classification

| Model | Accuracy | F1-score | Recall | Precision |
|---|---:|---:|---:|---:|
| Random Forest | 97.87% | 68.00% | 66.67% | 69.39% |
| XGBoost | 96.50% | 61.25% | 81.37% | 49.11% |

Random Forest provides the higher F1-score and precision, while
XGBoost detects a larger proportion of actual failures.

Accuracy must be interpreted alongside precision and recall due
to the imbalanced failure classification problem.

### 11.2 SHAP Feature Importance

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | Torque | 1.8598 |
| 2 | Tool wear | 1.7310 |
| 3 | Rotational speed | 1.1751 |
| 4 | Air temperature | 0.8166 |
| 5 | Process temperature | 0.4257 |

Torque and tool wear are the most influential features within
the trained classification model.

### 11.3 Remaining Useful Life Prediction

| Model | MAE (seconds) | RMSE (seconds) |
|---|---:|---:|
| Median baseline | 8,157.07 | 10,751.25 |
| LSTM | 8,037.78 | 9,758.08 |
| GRU | 7,700.56 | 9,471.47 |

The GRU provides:

- 5.60% improvement in MAE over the median baseline.
- 11.90% improvement in RMSE over the median baseline.

The absolute prediction errors remain substantial, and the GRU
does not outperform the baseline on every held-out bearing.

### 11.4 Stochastic Health Model Comparison

| Model | Mean predictive log score |
|---|---:|
| Fixed HMM | -5.8482 |
| Adaptive HMM | -5.4603 |
| HSMM | -5.6484 |

Higher predictive log scores are preferred.

The Adaptive HMM provides the highest mean predictive log score
among the evaluated stochastic models.

The exported replay includes 5,175 observations.

The exported results also contain a state-interpretation
limitation: observation 5,172 has the highest measured RMS
(0.59361) but is classified as Low/Normal. The final observation
also receives a Low/Normal label.

Consequently, predictive likelihood improvement does not establish
correct equipment alert calibration.

### 11.5 Synthetic Causal Effect Estimation

| Outcome | DoWhy estimated effect | True simulated effect |
|---|---:|---:|
| Next degradation | -0.3120 | -0.2981 |
| Failure risk | -0.2785 | -0.2625 |
| RUL proxy (seconds) | +6,239.43 | +5,961.50 |

The estimated effects are close to the effects defined by the
synthetic data-generating process.

Random common-cause and placebo-treatment refutations provide
additional consistency checks, but do not validate the effects
on physical equipment.

### 11.6 Simulated Intervention Ranking

| Rank | Intervention | Estimated degradation reduction |
|---:|---|---:|
| 1 | Improve lubrication | 0.1534 |
| 2 | Reduce load by 50% | 0.1455 |
| 3 | Reduce temperature | 0.0768 |

### 11.7 Maintenance Optimization

All 100 exported Pareto alternatives satisfied the illustrative
maintenance budget and failure-risk constraints.

One previously exported compromise recommendation was:

| Parameter | Value |
|---|---:|
| Repair intensity | Approximately 0% |
| Load reduction | 45.15% |
| Lubrication improvement | 0.0356% |
| Direct maintenance cost | 6.78 cost units |
| Expected total cost | 8.30 cost units |
| Expected downtime | 0.183 hours |
| Simulated failure risk | 1.53% |
| RUL proxy | 19,764.32 seconds |

Recommendations depend on the current equipment health belief.

These values demonstrate mathematical feasibility within the
illustrative optimization scenario rather than experimentally
validated maintenance effectiveness.

---

## 12. Interactive Dashboard

The NiceGUI application provides the following capabilities:

- Equipment identification.
- Current equipment health-state estimation.
- RMS vibration monitoring.
- Severity and alert display.
- Fixed HMM, Adaptive HMM and HSMM forecasts.
- Recorded or synthetic observation replay.
- Automatic replay.
- Replay reset.
- On-demand maintenance optimization.
- Experimental result tables.

### Dashboard Controls

| Control | Functionality |
|---|---|
| Next observation | Process the next replay observation |
| Reset replay | Restore the initial digital twin |
| Automatic replay | Advance observations using a UI timer |
| Optimize maintenance | Calculate a hypothetical maintenance recommendation |
| Experimental results | Display saved experiment outputs |
| REST API documentation | Access the available REST endpoints |

Automatic replay uses a software timer and does not necessarily
reproduce the original physical measurement intervals.

---

## 13. REST API

The FastAPI backend provides ten endpoints.

| Method | Endpoint | Functionality |
|---|---|---|
| GET | `/api/status` | Current equipment status |
| POST | `/api/sensor/update` | Process a sensor observation |
| POST | `/api/replay/step` | Advance replay |
| POST | `/api/replay/reset` | Reset equipment replay |
| GET | `/api/health/forecast` | Health probability forecasts |
| POST | `/api/maintenance/optimize` | Maintenance optimization |
| POST | `/api/signal/features` | Vibration feature extraction |
| POST | `/api/diagnosis/predict` | Machine failure prediction |
| POST | `/api/prognosis/rul` | RUL prediction |
| GET | `/api/results/{name}` | Retrieve experimental results |

Interactive API documentation:

http://127.0.0.1:8001/docs

The dashboard and API operate within a shared application process.

---

## 14. Generated Artifacts

| Output file | Purpose |
|---|---|
| `cwru_features.csv` | Extracted vibration features |
| `ims_ar_features.csv` | Autoregressive predictions and residuals |
| `replay.csv` | Replay observations |
| `monitoring.csv` | Digital twin health history |
| `classification_results.csv` | Classification performance |
| `shap_importance.csv` | Model explainability |
| `rul_results.csv` | RUL evaluation metrics |
| `rul_predictions.csv` | Prognosis predictions |
| `training_history.csv` | RUL training history |
| `stochastic_comparison.csv` | Stochastic model log scores |
| `synthetic_causal_data.csv` | Synthetic intervention data |
| `causal_effect_results.csv` | Estimated causal effects |
| `causal_root_cause_results.csv` | Intervention ranking |
| `counterfactual_results.csv` | Alternative maintenance outcomes |
| `pareto.csv` | Pareto-optimal maintenance alternatives |
| `recommendation.csv` | Selected maintenance strategy |

Serialized model artifacts and additional causal refutation
outputs are also generated during the experiments.

Only trusted locally generated model artifacts should be loaded.

---

## 15. Testing and Validation

The repository contains 49 automated test cases:

- 6 core functional test cases.
- 43 edge-case and input validation test cases.

### Run All Tests

Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

macOS:

```bash
.venv/bin/python -m pytest -v
```

### Run Core Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_core.py -v
```

### Run Edge-Case Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_edge_cases.py -v
```

### Check Python Syntax

```powershell
.\.venv\Scripts\python.exe -m compileall -q digital_twin tests main.py pipeline.py
```

### Test Coverage Areas

| Testing category | Implemented checks |
|---|---|
| Signal processing | Window generation and feature consistency |
| Input validation | Invalid dimensions, missing values and nonnumeric inputs |
| Filtering | Invalid sampling and cutoff frequencies |
| Dataset loading | Missing, empty and corrupted MATLAB/CSV files |
| Download handling | Retry behavior and mocked network failures |
| Health models | Probability normalization and forecasting |
| Maintenance | Simulated intervention outcome consistency |
| Digital twin | State updates, iteration and string representation |
| REST API | Invalid requests and selected successful responses |

An earlier Windows execution under Python 3.12.10 passed all
49 tests. The final documentation revision requires a fresh
runtime verification.

The tests establish functional behavior for the tested scenarios,
not comprehensive industrial predictive accuracy.

---

## 16. Course Requirement Mapping

### Part 1: Mandatory Python Programming Components

| No. | Requirement | Implementation evidence |
|---:|---|---|
| 1 | Classes and inheritance/composition | `HealthModel`, `FixedHMM`, `AdaptiveHMM`, `HSMM`, `DigitalTwin` |
| 2 | Meaningful functions | `clean_signal()`, `extract_features()`, `train_classifiers()` |
| 3 | Advanced Python libraries | NumPy, Pandas, SciPy, PyTorch and Scikit-learn |
| 4 | Exception handling and Pytest | Dataset errors, signal validation and 49 test cases |
| 5 | Meaningful data I/O | CSV, MATLAB, GraphML and serialized model artifacts |
| 6 | Loops and conditional statements | Dataset retries, training, sensor replay and validation |
| 7 | Mutable and immutable types | Lists, dictionaries, sets, strings, numbers and tuples |
| 8 | Special methods and operator overloading | `DigitalTwin.__str__()`, `MaintenanceStrategy.__lt__()` |
| 9 | Docstrings, header information and comments | Documented application classes, methods, functions and tests |
| 10 | `__name__` | Command-line execution guard in `pipeline.py` |

The latest inspected application and test source contains
docstrings for all 115 class and function definitions.
The package initializer remains an empty module.

### Part 2: Additional Python Programming Components

| Component | Implementation |
|---|---|
| Comprehension | Dataset source dictionaries and column validation |
| Built-in modules | `pathlib`, `argparse`, `collections`, `dataclasses` |
| Generator function | `generate_windows()` |
| Generator expression | RMS column selection and maintenance strategy selection |
| Special functions | `zip()`, `lambda` |
| Decorators | `@dataclass`, `@abstractmethod`, `@property`, API routes |
| Closure | Nested causal and optimization functions |
| Linear data structure | FIFO `deque` in `SensorStream` |

Additional iterator functionality is implemented through
`SensorStream.__iter__()` and `SensorStream.__next__()`.

### Grading Rubric Mapping

| Grading criterion | Maximum points | Project evidence |
|---|---:|---|
| Program correctness | 20 | Functional tests, experimental results and application execution |
| Part 1 requirements | 20 | Object-oriented programming and mandatory components |
| Part 2 requirements | 10 | Multiple advanced Python components |
| Code structure | 5 | Separate Python modules and notebook; notebook integration pending |
| Naming and formatting | 5 | Descriptive variable and function names |
| Documentation | 5 | Module, class and function documentation |
| Logical program flow | 5 | Modular pipeline stages |
| README completeness | 8 | Setup, dataset provenance, testing and requirement mappings |
| Video pitch | 5 | Project video link to be provided |
| Video demonstration | 7 | Live program demonstration to be provided |
| **Total** | **90** | |

This mapping documents the implementation evidence and does not
represent an awarded grade.

---

## 17. Limitations

1. The application is an educational research prototype.

2. The datasets represent separate equipment experiments rather
   than synchronized measurements from one physical asset.

3. Causal effects and maintenance intervention outcomes rely on
   illustrative structural equations.

4. The maintenance RUL proxy is not the direct prediction of
   the trained GRU model.

5. HMM health-state labels require additional calibration,
   particularly for observations outside the training regime.

6. HSMM state durations are estimated heuristically.

7. Recorded-data replay is not equivalent to live industrial
   sensor integration.

8. The application uses in-memory equipment state and does not
   implement persistent storage or enterprise authentication.

9. External data availability and unpinned dependency versions
   can affect reproducibility.

10. Full notebook-module integration and fresh-kernel execution
    remain outstanding in the inspected repository.

---

## 18. Team Members

| Name | GitHub | Stevens Email ||
|---|---|---|---|
| Abhishek Prithvi Teja Angadala | prithvi1029 | aangadal@stevens.edu |  |
| Viraj Bhingradiya | virajbhingradiya | vbhingra@stevens.edu |  |

Confirm the required personal information with both team members
and the instructor before publishing it in the public repository.

### Individual Contributions

**Abhishek Prithvi Teja Angadala**

- Repository setup.
- Integration of the initial implementation.
- Local application execution and testing.
- Initial project commit with the package, pipeline, notebook and core tests (`0f58d07`).
- Documentation and readability updates in `digital_twin/`, `main.py` and `pipeline.py` (`6a172a1`, `6f1811a`, `33e3fcd`).
- Documentation and readability updates to the core and edge-case tests (`7ee2e7a`).
- README structure and content (`6a172a1`, `6710e72`).
- Merging pull requests #1 and #2.

**Viraj Bhingradiya**

- Dataset loading and error-handling improvements.
- Signal input validation.
- DigitalTwin string representation.
- Edge-case testing.
- Installation and dataset documentation, as recorded in pull request #1.

Contribution descriptions must reflect the actual work completed.

GitHub contribution history can be inspected using:

```bash
git shortlog -sne --no-merges HEAD
git log --oneline --all
```

---

## 19. Project Video

**Unlisted YouTube video:** https://youtu.be/lkTl7lG6W7U

The video presents the engineering problem, intended users,
project functionalities and achieved capabilities.

The live demonstration should show the working program,
recorded-data replay, health forecasts, experimental results,
maintenance optimization and modular Python implementation.

---

## 20. Academic Integrity and Data Disclosure

The project uses publicly accessible industrial datasets,
public synthetic predictive maintenance data and programmatically
generated synthetic causal and demonstration observations.

The synthetic maintenance results are presented as hypothetical
scenario outcomes and not experimentally verified physical effects.

AI assistance has been used in project-related work, including
documentation and code discussion. The team must accurately
document its full scope, distinguish independently authored
contributions from assisted work, and confirm permitted use
with the course instructor.

---

## 21. Repository

https://github.com/prithvi1029/Adaptive-Causal-Digital-Twin

Stevens Institute of Technology

Engineering Programming: Python — Fall 2026