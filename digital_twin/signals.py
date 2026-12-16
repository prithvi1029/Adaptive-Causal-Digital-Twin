import numpy as np
import pandas as pd
from scipy.signal import butter,sosfiltfilt
from scipy.stats import kurtosis,skew
from .config import FS,CUTOFF,WINDOW,STRIDE

def clean_signal(signal):
    x=pd.Series(np.asarray(signal).ravel()).replace([np.inf,-np.inf],np.nan).interpolate().bfill().ffill().to_numpy()
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid signal')
    return x

def filter_signal(signal,fs=FS,cutoff=CUTOFF):
    return sosfiltfilt(butter(4,cutoff,fs=fs,btype='low',output='sos'),clean_signal(signal))

def generate_windows(signal,size=WINDOW,stride=STRIDE):
    if size<=0 or stride<=0: raise ValueError('Positive size and stride required')
    for i in range(0,len(signal)-size+1,stride): yield signal[i:i+size]

def extract_features(signal,fs=FS):
    rows=[]
    for x in generate_windows(filter_signal(signal,fs)):
        rms=np.sqrt(np.mean(x*x)); peak=np.max(np.abs(x)); std=np.std(x)
        fft=np.abs(np.fft.rfft(x-x.mean())); freq=np.fft.rfftfreq(len(x),1/fs)
        rows.append(dict(mean=x.mean(),std=std,variance=x.var(),rms=rms,kurtosis=kurtosis(x,fisher=False) if std else 0,skewness=skew(x) if std else 0,peak=peak,peak_to_peak=np.ptp(x),crest_factor=peak/max(rms,1e-10),spectral_energy=x.var(),dominant_frequency=freq[np.argmax(fft)]))
    if not rows: raise ValueError('Signal too short')
    return pd.DataFrame(rows)
