import requests
import pandas as pd
from scipy.io import loadmat
from .config import DATA

def download_datasets():
    sources = {
        **{f'cwru/{n}.mat': f'https://engineering.case.edu/sites/default/files/{n}.mat' for n in (97,105,118,130)},
        **{f'ims/test{n}_features.csv': f'https://raw.githubusercontent.com/bhavjeetsinghh/ims-bearing-label-free-early-warning/main/data/test{n}_features.csv' for n in (1,2,3)},
        'femto/femto_features.csv': 'https://raw.githubusercontent.com/bhavjeetsinghh/bearing-early-warning-transfer/main/data/femto_features.csv',
        'ai4i/ai4i.csv': 'https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip',
    }
    for name,url in sources.items():
        path = DATA/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists(): continue
        temp = path.with_suffix('.part')
        if name.endswith('.mat'):
            response = requests.get(url,timeout=120); response.raise_for_status()
            temp.write_bytes(response.content); loadmat(temp,appendmat=False)
        else:
            pd.read_csv(url,compression='zip' if name.startswith('ai4i') else None).to_csv(temp,index=False)
        temp.replace(path)
        print('Downloaded',name)

def load_vibration(path):
    data=loadmat(path)
    key=next((k for k in data if 'DE_time' in k),None)
    if key is None: raise ValueError('Drive-end signal missing')
    return data[key].flatten()
