import io
import time
import zipfile
from pathlib import Path
import numpy as np
import requests
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from .config import DATA

SOURCES={
    **{f'cwru/{n}.mat':f'https://engineering.case.edu/sites/default/files/{n}.mat' for n in (97,105,118,130)},
    **{f'ims/test{n}_features.csv':f'https://raw.githubusercontent.com/bhavjeetsinghh/ims-bearing-label-free-early-warning/main/data/test{n}_features.csv' for n in (1,2,3)},
    'femto/femto_features.csv':'https://raw.githubusercontent.com/bhavjeetsinghh/bearing-early-warning-transfer/main/data/femto_features.csv',
    'ai4i/ai4i.csv':'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip',
}

class DatasetError(RuntimeError): pass

def parse_download(name,content):
    # Parsed before saving, so an HTML error page or a cut download is never kept as data.
    if name.endswith('.mat'): loadmat(io.BytesIO(content)); return content
    data=pd.read_csv(io.BytesIO(content),compression='zip' if name.startswith('ai4i') else None)
    if data.empty: raise ValueError('no rows')
    return data.to_csv(index=False).encode()

def download_file(name,url,retries=3,wait=2):
    path=DATA/name; path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix('.part'); error=None
    for attempt in range(1,retries+1):
        try:
            response=requests.get(url,timeout=120); response.raise_for_status()
            temp.write_bytes(parse_download(name,response.content)); temp.replace(path); return path
        except (requests.RequestException,ValueError,MatReadError,zipfile.BadZipFile,OSError) as exc:
            error=exc; temp.unlink(missing_ok=True)
            if isinstance(exc,requests.HTTPError) and exc.response is not None and exc.response.status_code<500: break
            if attempt<retries: time.sleep(wait)
    raise DatasetError(f'{name}: {error}')

def download_datasets(retries=3):
    failed=[]
    for name,url in SOURCES.items():
        path=DATA/name
        if path.is_file() and path.stat().st_size: continue
        try: download_file(name,url,retries); print('Downloaded',name)
        except DatasetError as exc: failed.append(str(exc)); print('Failed',name)
    if failed: raise DatasetError('Download failed:\n  '+'\n  '.join(failed)+'\nPlace these files in data/ and run python pipeline.py --skip-download')

def load_table(name,columns=()):
    path=DATA/name
    if not path.is_file(): raise FileNotFoundError(f'{path} not found. Run python pipeline.py or place the file there')
    try: data=pd.read_csv(path)
    except (ValueError,UnicodeDecodeError) as exc: raise DatasetError(f'{name} is empty or not a valid CSV') from exc
    names={str(c).strip().lower() for c in data}; missing=[c for c in columns if c.lower() not in names]
    if missing: raise DatasetError(f'{name} is missing columns: {", ".join(missing)}')
    if data.empty: raise DatasetError(f'{name} has no rows')
    return data

def load_vibration(path):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f'{path} not found. Run python pipeline.py or place the CWRU file there')
    try: data=loadmat(path)
    except (ValueError,MatReadError,OSError) as exc: raise DatasetError(f'{path.name} is not a readable MATLAB file') from exc
    key=next((k for k in data if 'DE_time' in k),None)
    if key is None: raise ValueError('Drive-end signal missing')
    signal=np.asarray(data[key],dtype=float).ravel()
    if not signal.size: raise ValueError('Drive-end signal empty')
    return signal
