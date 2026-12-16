from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'results'
SEED = 42
FS = 12000
CUTOFF = 5000
WINDOW = 2048
STRIDE = 1024
HORIZON = 30
for folder in (DATA, MODELS, RESULTS):
    folder.mkdir(exist_ok=True)
