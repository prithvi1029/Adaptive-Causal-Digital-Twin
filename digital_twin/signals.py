import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt
from scipy.stats import kurtosis,skew
from .config import FS,CUTOFF,WINDOW,STRIDE

def clean_signal(signal,max_missing=.2):
    try: x=np.squeeze(np.asarray(signal,dtype=float))
    except (TypeError,ValueError) as exc: raise ValueError('Signal must contain only numbers') from exc
    if x.ndim==0: raise ValueError('Signal must be a list or array of samples')
    if x.ndim!=1: raise ValueError('Signal must be one channel (1-D)')
    if not len(x): raise ValueError('Signal is empty')
    missing=~np.isfinite(x)
    if missing.all(): raise ValueError('Signal has no finite samples')
    if missing.mean()>max_missing: raise ValueError(f'Signal has {missing.mean():.0%} missing or infinite samples, limit is {max_missing:.0%}')
    x=pd.Series(np.where(missing,np.nan,x)).interpolate().bfill().ffill().to_numpy()
    if np.ptp(x)==0: raise ValueError('Signal is constant; check the sensor')
    return x

def filter_signal(signal,fs=FS,cutoff=CUTOFF):
    if not fs>0 or not 0<cutoff<fs/2: raise ValueError('Need fs > 0 and 0 < cutoff < fs/2')
    return sosfiltfilt(butter(4,cutoff,fs=fs,btype='low',output='sos'),clean_signal(signal))

def generate_windows(signal,size=WINDOW,stride=STRIDE):
    if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<=0 for v in (size,stride)): raise ValueError('Positive integer size and stride required')
    for i in range(0,len(signal)-size+1,stride): yield signal[i:i+size]

def extract_features(signal,fs=FS):
    signal=clean_signal(signal)
    if len(signal)<WINDOW: raise ValueError(f'Signal too short: need at least {WINDOW} samples, got {len(signal)}')
    rows=[]
    for x in generate_windows(filter_signal(signal,fs)):
        rms=np.sqrt(np.mean(x*x)); peak=np.max(np.abs(x)); std=np.std(x)
        fft=np.abs(np.fft.rfft(x-x.mean())); freq=np.fft.rfftfreq(len(x),1/fs)
        rows.append(dict(mean=x.mean(),std=std,variance=x.var(),rms=rms,kurtosis=kurtosis(x,fisher=False) if std else 0,skewness=skew(x) if std else 0,peak=peak,peak_to_peak=np.ptp(x),crest_factor=peak/max(rms,1e-10),spectral_energy=x.var(),dominant_frequency=freq[np.argmax(fft)]))
    if not rows: raise ValueError('Signal too short')
    return pd.DataFrame(rows)
