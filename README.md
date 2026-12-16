Adaptive Causal Digital Twin

A Python research prototype for industrial equipment health monitoring, predictive maintenance and constrained maintenance planning.

Course: Engineering Programming: Python (AAI/CPE/EE 551), Fall 2026 — Stevens Institute of Technology
Recommended environment: Python 3.12

Submission preparation note: Complete the team details and video link below, verify the final notebook imports the project's modules, and rerun the submitted version from a fresh clone. This README is an AI-assisted documentation draft; use it only if permitted by the course instructor and revise the assistance/contribution disclosure to accurately reflect the work performed.

1. Project overview

Unexpected equipment degradation can lead to production interruptions, unnecessary maintenance and equipment failure. This project explores how vibration measurements and machine operating variables can be used to identify abnormal behavior, estimate remaining life and support maintenance decisions.

The intended users are maintenance engineers, equipment reliability analysts and students studying predictive maintenance. The application provides an interactive environment for examining sensor observations, comparing models and exploring hypothetical maintenance scenarios.

Main functionalities

Clean and filter vibration signals and extract statistical and frequency-domain features.

Diagnose machine failures with Random Forest and XGBoost classifiers.

Explain XGBoost predictions using SHAP feature importance.

Estimate bearing health using fixed HMM, adaptive HMM and duration-aware HSMM models.

Predict remaining useful life (RUL) with LSTM and GRU networks.

Estimate maintenance effects and explore counterfactual interventions using a synthetic structural causal model.

Find constrained maintenance alternatives using NSGA-II multi-objective optimization.

Replay recorded or synthetic observations through a NiceGUI dashboard and FastAPI service.

Architecture

flowchart TD
    A[CWRU vibration samples] --> B[Signal processing and feature extraction]
    C[AI4I operating measurements] --> D[Random Forest / XGBoost / SHAP]
    E[NASA IMS bearing features] --> F[AR residuals and stochastic health models]
    G[FEMTO bearing trajectories] --> H[LSTM / GRU RUL]
    F --> I[DigitalTwin and observation replay]
    J[Synthetic causal model] --> K[Maintenance scenario optimization]
    I --> K
    B --> L[Experimental results]
    D --> L
    H --> L
    F --> L
    J --> L
    K --> L
    I --> M[FastAPI and NiceGUI]
    K --> M
    L --> M

The datasets represent different equipment and experiments. Their predictions are not fused into one validated physical asset. Maintenance planning uses the IMS health belief and illustrative scenario equations.

2. Repository structure

Adaptive-Causal-Digital-Twin/
├── main.ipynb              # Course notebook (module integration to verify)
├── pipeline.py             # Experiment orchestration and synthetic demo
├── main.py                 # FastAPI / NiceGUI server entry point
├── requirements.txt        # Python dependencies
├── README.md
├── digital_twin/
│   ├── __init__.py
│   ├── config.py           # Paths and processing settings
│   ├── data.py             # Downloads, parsing and dataset loading
│   ├── signals.py          # Cleaning, filtering, windows and features
│   ├── diagnosis.py        # AR residuals, RF, XGBoost and SHAP
│   ├── health.py           # GMM, HMM, adaptive HMM and HSMM
│   ├── prognosis.py        # LSTM and GRU RUL experiments
│   ├── twin.py             # Equipment, SensorStream and DigitalTwin
│   ├── causal.py           # Synthetic causal experiments
│   ├── optimization.py     # NSGA-II and compromise solution selection
│   ├── api.py              # REST endpoints and shared twin service
│   └── frontend.py         # Dashboard and experimental results page
├── tests/
│   ├── test_core.py
│   └── test_edge_cases.py
├── data/                   # Downloaded locally
├── models/                 # Generated locally
└── results/                # Generated locally

The data, models and results directories are generated or populated locally. Pretrained model artifacts are not required for the synthetic demo.

3. Environment and dependencies

Use Python 3.12 for the course submission. Other Python versions are not claimed to have been verified for the final version.

Purpose

Libraries

Numerical and scientific computing

NumPy, Pandas, SciPy

Statistical analysis

Statsmodels

Classification and preprocessing

Scikit-learn, XGBoost

Explainable AI

SHAP

Stochastic modeling

hmmlearn

Deep learning

PyTorch

Causal inference

DoWhy, NetworkX

Optimization

Pymoo

Data handling and serialization

Requests, Joblib

Web application

FastAPI, Uvicorn, NiceGUI, Plotly

Testing

PyTest, HTTPX

Notebook environment

Jupyter Notebook, IPython kernel

The runtime dependencies are listed in requirements.txt. Jupyter-related packages are installed separately below. Package versions are currently unpinned; record the exact versions used for the final tested release.

4. Installation and execution

4.1 Windows (VS Code and PowerShell)

Prerequisites: Git, Python 3.12 and VS Code with the Python and Jupyter extensions.

Clone your team's repository, or navigate into your existing local copy:

git clone https://github.com/prithvi1029/Adaptive-Causal-Digital-Twin.git
cd Adaptive-Causal-Digital-Twin
code .

Open Terminal → New Terminal in VS Code. Run:

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install notebook ipykernel
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check

Select .venv\Scripts\python.exe using Ctrl+Shift+P → Python: Select Interpreter.

The following commands use the virtual environment's Python directly, so activation is not required.

Quick offline demo

.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe pipeline.py --demo
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8001

Open the dashboard at http://127.0.0.1:8001/.

The demo generates synthetic RMS observations and assumed model parameters. It does not download public datasets or train the fault classifiers and RUL networks.

4.2 macOS

Prerequisites: Git, VS Code and Python 3.12. The following setup assumes Homebrew is installed (https://brew.sh).

brew install python@3.12 libomp
git clone https://github.com/prithvi1029/Adaptive-Causal-Digital-Twin.git
cd Adaptive-Causal-Digital-Twin
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install notebook ipykernel
.venv/bin/python --version
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python pipeline.py --demo
.venv/bin/python -m uvicorn main:app --port 8001

Select .venv/bin/python as your VS Code interpreter. Compatibility with the available PyTorch and XGBoost builds must be checked for the Mac's processor architecture. The final macOS execution has not been independently verified.

4.3 Main Jupyter Notebook

The course requires main.ipynb to be the main program and import supporting Python modules.

Register the local environment as a notebook kernel:

Windows

.\.venv\Scripts\python.exe -m ipykernel install --user --name digital-twin-312 --display-name "Digital Twin Python 3.12"
code main.ipynb

macOS

.venv/bin/python -m ipykernel install --user --name digital-twin-312 --display-name "Digital Twin Python 3.12"
code main.ipynb

Open main.ipynb from the repository root.

Select Digital Twin Python 3.12 in the kernel selector.

Review dataset requirements and any cells that download files or train models.

Restart the kernel and run all cells in order.

Review the resulting tables and figures for errors.

Verification still required: the previously inspected notebook contained standalone implementations instead of imports from digital_twin/. Confirm that the submitted notebook invokes the existing module functions/classes and runs successfully from a clean environment. The successful CLI/dashboard execution is not a substitute for this requirement.

4.4 Full recorded-data experiments

Stop the server with Ctrl+C before generating new artifacts.

Windows — shorter training experiment (two epochs per RUL model)

.\.venv\Scripts\python.exe pipeline.py --epochs 2
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8001

macOS — shorter training experiment

.venv/bin/python pipeline.py --epochs 2
.venv/bin/python -m uvicorn main:app --port 8001

For the default ten-epoch RUL experiment, omit --epochs 2.

If all required datasets have already been placed in their expected directories, use:

.\.venv\Scripts\python.exe pipeline.py --skip-download --epochs 2

On macOS substitute .venv/bin/python for the Windows executable.

If downloading fails, consult the dataset filenames in Section 5 and obtain the correct authorized files. The download module reports failures together; a nonempty existing file may be reused without a fresh validation check.

Full training is CPU-based and may take time. Running the demo or training again can overwrite existing model and result artifacts; preserve earlier results separately if needed. Do not load untrusted serialized model artifacts.

4.5 Using the dashboard

Page

Address

Monitoring dashboard

http://127.0.0.1:8001/

Experimental results

http://127.0.0.1:8001/results

Interactive REST API documentation

http://127.0.0.1:8001/docs

Next observation: advance recorded or synthetic replay by one observation.

Reset replay: restore the initial twin and replay position.

Automatic replay: process observations on a one-second UI timer; this is not necessarily the original measurement interval.

Optimize maintenance: calculate a synthetic maintenance compromise using the current health belief.

Experimental results: inspect saved classification, SHAP, RUL, stochastic and causal results after recorded-data experiments.

If port 8001 is occupied, choose another port using --port 8002 and update the browser URL accordingly.

5. Dataset sources and provenance

Dataset

Source and local files

Application

CWRU Bearing Data

Case Western Reserve University Bearing Data Center; data/cwru/97.mat, 105.mat, 118.mat, 130.mat

Windowed vibration features; pipeline uses drive-end signal from 105.mat

NASA IMS

IMS Bearings, NASA data portal; processed features from IMS feature repository; data/ims/test1_features.csv through test3_features.csv

AR residual analysis, HMM/HSMM training and replay

FEMTO-ST PRONOSTIA

IEEE PHM 2012 Challenge; processed features from Bearing feature repository; data/femto/femto_features.csv

Bearing-disjoint LSTM and GRU RUL experiments (learning set, horizontal sensor)

AI4I 2020

UCI Machine Learning Repository, dataset 601; CC BY 4.0 as specified in existing project documentation; data/ai4i/ai4i.csv

Random Forest, XGBoost and SHAP

Synthetic experiments

Generated using the structural equations and seeded random number generators in causal.py and pipeline.py

Causal effects, refutation, scenario comparisons and demo replay

The CWRU 97.mat normal measurement is documented as sampled at 48 kHz; the fault files used for the 12 kHz processing configuration are separate. Do not assume every CWRU file uses the same sampling frequency.

The IMS and FEMTO downloads are third-party processed feature files, not original raw measurement archives. Source URLs, redistribution rights and authorization for these processed files must be independently checked before final submission. Public accessibility is not proof of permission to redistribute.

The synthetic causal dataset consists of 10,000 observations generated using explicit structural equations, not observations from physical machinery. The numerical simulation is programmatic; the team must disclose any AI assistance in developing the generator or other project code accurately under the course policy.

6. Experimental results

The following results are from the exported experiment outputs supplied on December 16, 2026. The RUL run used two training epochs. These are measured experiment outputs, not new independent replication of the final repository version.

6.1 Failure classification (AI4I)

Model

Accuracy

F1

Recall

Precision

Random Forest

97.87%

68.00%

66.67%

69.39%

XGBoost

96.50%

61.25%

81.37%

49.11%

Random Forest provides the higher F1-score and precision. XGBoost detects a larger fraction of failures but generates more false positives. Accuracy alone is insufficient for an imbalanced failure classification task.

Mean absolute SHAP importance ranks torque (1.860), tool wear (1.731), rotational speed (1.175), air temperature (0.817) and process temperature (0.426). SHAP explains model predictions rather than establishing physical causality.

6.2 RUL prediction (FEMTO)

Model

MAE (seconds)

RMSE (seconds)

Median baseline

8,157.07

10,751.25

LSTM

8,037.78

9,758.08

GRU

7,700.56

9,471.47

GRU reduces MAE by 5.60% and RMSE by 11.90% relative to the baseline, but its absolute errors remain substantial. It does not beat the baseline for every held-out bearing. More development and independent evaluation are required. RUL is defined as time to the recorded endpoint rather than an independently validated physical failure time.

6.3 Stochastic health estimation (IMS)

Model

Mean predictive log score (higher is better)

Fixed HMM

-5.8482

Adaptive HMM

-5.4603

HSMM

-5.6484

The adaptive HMM has the highest predictive log score of the three models. The exported replay includes 5,175 observations.

Important limitation: observation 5,172 has the highest recorded RMS (0.59361) but is classified as Low/Normal. The final observation also receives a Low/Normal label. This inconsistency indicates that better predictive likelihood does not guarantee correct vibration-state interpretation. Investigate emission distributions, training support and the state ordering before trusting the alerts or recommendations.

6.4 Synthetic causal effects

Outcome

DoWhy estimated effect

True simulated effect

Next degradation

-0.3120

-0.2981

Failure risk

-0.2785

-0.2625

RUL proxy (seconds)

+6,239.43

+5,961.50

The estimates are close to the effects defined by the synthetic data-generating process. Adding a random common cause leaves the degradation estimate nearly unchanged; a permuted placebo treatment produces an effect near zero. These refutations used ten simulations and do not validate real maintenance outcomes.

The simulated intervention ranking is improved lubrication (0.1534 degradation reduction), 50% load reduction (0.1455), and temperature reduction (0.0768) for the specific scenarios considered.

6.5 Synthetic maintenance optimization

NSGA-II optimizes three objectives: expected cost, expected downtime and RUL proxy. It uses repair intensity, load reduction and lubrication improvement as decision variables. Direct maintenance cost must be at most 30 cost units and modeled failure risk at most 0.35.

All 100 exported Pareto alternatives satisfied these two constraints. The offline recommendation from the saved final replay belief was:

Quantity

Value

Repair intensity

Approximately 0%

Load reduction

45.15%

Lubrication improvement

0.0356%

Direct maintenance cost

6.78 cost units

Expected total cost

8.30 cost units

Expected downtime

0.183 hours

Simulated failure risk

1.53%

RUL proxy

19,764.32 seconds

This recommendation depends on the final estimated health belief, which has the state-interpretation limitation described above. Interactive recommendations change with the current replay observation. Mathematical feasibility is not proof of industrial reliability.

6.6 Generated outputs

File

Description

cwru_features.csv

Vibration features (117 windows in the exported run)

ims_ar_features.csv

AR predictions and residuals

replay.csv, monitoring.csv

Sensor replay and evolving health estimates

classification_results.csv, shap_importance.csv

Diagnosis performance and explanations

rul_results.csv, rul_predictions.csv, training_history.csv

Prognosis performance and training curves

stochastic_comparison.csv

Mean predictive log scores

synthetic_causal_data.csv, causal_effect_results.csv

Simulation and estimated effects

causal_root_cause_results.csv, counterfactual_results.csv

Intervention analysis

random_common_cause.txt, placebo_treatment_refuter.txt

Causal refutation summaries

pareto.csv, recommendation.csv

Maintenance alternatives and compromise

7. Course requirement mapping

Part 1 — required Python components

Requirement

Evidence in the implementation

1. Meaningful classes and inheritance/composition

health.py: HealthModel, FixedHMM, AdaptiveHMM, HSMM; twin.py: DigitalTwin composed of equipment and stochastic health models

2. At least two meaningful functions

signals.py: clean_signal, extract_features; diagnosis.py: train_ar, train_classifiers

3. At least two advanced libraries

NumPy for probability and signal calculations; Pandas for datasets/results; SciPy for filters and Gaussian likelihoods; PyTorch for RUL networks

4. Exception handling and functional PyTest

data.py: file/download errors; signals.py: invalid inputs; tests/test_core.py, tests/test_edge_cases.py

5. Meaningful data I/O

CSV and MATLAB input, CSV/GraphML outputs and locally saved model parameters

6. At least two loops and two conditionals

Dataset download/retry loops, sequence generation and model training; signal validation and artifact existence checks

7. Mutable and immutable types

Dictionaries for model collections; lists for history; strings for equipment identifiers; tuples for returned values and configuration collections

8. Special methods

DigitalTwin.__str__; MaintenanceStrategy.__lt__ used in min-based selection

9. Docstrings, headers and comments

Documentation revisions prepared for modules/classes/methods; verify the saved final files, including tests, entry points and package initializer

10. Use of __name__

pipeline.py: command-line execution guarded by if __name__ == '__main__':

Part 2 — additional Python components

At least four are required. The implementation contains the following examples:

Component

Example

Comprehension

data.py: required-column validation using set/list comprehensions

Built-in module

pathlib, collections, dataclasses, copy, abc

Generator function

signals.generate_windows(), using yield

Special function

zip() in causal.py; lambda callback in frontend.py

Decorator

@dataclass, @abstractmethod, @property, web route decorators

Closure

Nested next_deg() and intervene() access the enclosing simulation variables

Linear data structure

SensorStream uses a FIFO deque

Iterator protocol (additional concept)

SensorStream.__iter__ and SensorStream.__next__

Grading rubric evidence and final verification

Category

Points

Evidence / verification task

Program correctness

20

Existing 49 passing tests, exported outputs and demonstrated dashboard; rerun final version and notebook

Part 1 requirements

20

Mappings above; review saved documentation and actual usage

Part 2 requirements

10

Multiple implemented concepts listed above

Code structure

5

Supporting modules present; notebook-module integration must be verified

Naming/formatting

5

Descriptive module names and revised formatting; review final diff

Docstrings and comments

5

Verify all changed files and test documentation

Logical flow

5

Pipeline separates data, training, replay and optimization; remove duplicate notebook implementations where appropriate

README completeness

8

Setup, data sources, results, mappings and team details; complete remaining placeholders

Video pitch

5

Provide completed unlisted 1–2 minute pitch

Video demonstration

7

Provide completed live program demo within the 3–4 minute video

This table maps available evidence and remaining work; it is not a claim that all marks have been earned.

8. Testing and reproducibility

Run all tests from the project root:

.\.venv\Scripts\python.exe -m compileall -q digital_twin pipeline.py main.py
.\.venv\Scripts\python.exe -m pytest -v

On macOS use .venv/bin/python.

The test suite covers core models and maintenance optimization, invalid signals and window parameters, dataset errors, mocked download failures, sensor replay and invalid API inputs.

Recorded environment checks

Earlier team documentation reports 49 passing tests on Linux, Python 3.12.3, and successful demo/server checks. The Windows terminal also showed 49 passing tests in the Python 3.12 virtual environment before subsequent documentation changes.

Team documentation reports a complete two-epoch recorded-data run on Windows with Python 3.12.13. The latest exported results show two-epoch training and completed experiment outputs.

The earlier reported package set included NumPy 2.4.6, Pandas 3.1.2, Scikit-learn 1.10.0, XGBoost 3.4.1, PyTorch 2.15.0, DoWhy 0.14 and NiceGUI 4.2.0. These are recorded environment values, not dependency pins or independently verified compatibility guarantees.

Final clean-clone testing, notebook integration, macOS execution and the post-documentation test run must be verified for the actual submitted commit.

9. Limitations and responsible interpretation

This project is an educational research prototype, not production-ready industrial software.

The datasets are separate experiments, not synchronized observations from one physical machine.

The demo uses synthetic sensor readings. The causal and maintenance components rely on illustrative structural equations, cost units, risk thresholds and degradation levels.

HMM state labels reflect fitted emission regimes, not independently validated failure classes; the exported results show state misinterpretation at elevated RMS.

RUL prediction errors remain substantial, and HSMM durations are estimated heuristically.

The spectral_energy feature duplicates variance as a centered signal-energy proxy for compatibility.

Replay is not live sensor acquisition. The API maintains state in memory within one server process, and manual observations do not move the recorded replay cursor.

No authentication, persistent database, MQTT integration or production deployment is provided.

No pretrained artifacts are shipped. External dataset access and unpinned dependencies may affect reproducibility.

Clean-clone verification and the course's notebook requirement are essential before submission.

10. Team members and contributions

Name

GitHub

Stevens email

Stevens ID

Abhishek Prithvi Teja Angadala

prithvi1029

[Fill in]

[Fill in]

Viraj Bhingradiya

virajbhingradiya

[Fill in]

[Fill in]

Confirm the registered names and obtain each member's approval before publishing personal information. Ask the instructor how to supply student IDs securely if public disclosure is not appropriate.

Contributions

Abhishek Prithvi Teja Angadala: repository setup, initial implementation integration and local testing; [complete with independently performed and verified contributions, commit references and the actual scope of AI assistance].

Viraj Bhingradiya: dataset-loading and error-handling improvements, signal input validation, DigitalTwin string representation, edge-case tests and installation/dataset documentation, as recorded in merged pull request #1.

Review the contribution history with:

git shortlog -sne --no-merges HEAD
git log --oneline --all

Document actual work and confirm at least five meaningful commits per team member; formatting-only changes and merge commits alone do not establish meaningful independent contributions. Follow the instructor's prohibition on AI-assisted project design, and accurately disclose assistance instead of representing generated work as independently authored.

11. Project Video

Unlisted YouTube video: [Insert the actual URL after uploading]

The required 3–4 minute video should include:

A 1–2 minute pitch: industrial maintenance problem, intended users, benefits and achieved capabilities.

A two-minute live demonstration: execute the notebook/program; show replay, health forecasts, experimental results and the synthetic maintenance optimization; explain the supporting modules.

Verify that the video is accessible without requiring a viewer's approval.

12. Final submission checklist

Final code merged into the public default main branch.

Python 3.12 environment and dependencies verified from a fresh clone.

Main notebook imports supporting modules and runs successfully.

All tests rerun on the final commit.

Dataset access, provenance and permitted usage confirmed.

Results and important limitations accurately documented.

Module, class, function and test documentation reviewed.

Team details, contributions and meaningful commit history verified.

Instructor guidance on AI-use restrictions followed and disclosed.

Accessible unlisted video link added.

README instructions tested exactly as written.

Repository: https://github.com/prithvi1029/Adaptive-Causal-Digital-Twin