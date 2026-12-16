import numpy as np
import pytest
import requests
from scipy.io import savemat
from sklearn.preprocessing import StandardScaler
from fastapi.testclient import TestClient
import digital_twin.data as data
import digital_twin.api as api
from digital_twin.data import DatasetError,load_table,load_vibration,download_datasets
from digital_twin.signals import clean_signal,filter_signal,generate_windows,extract_features
from digital_twin.health import FixedHMM,AdaptiveHMM,HSMM
from digital_twin.twin import DigitalTwin,Equipment,SensorStream

RNG=np.random.default_rng(42)
GOOD=RNG.normal(size=4096)

@pytest.fixture
def twin():
    a=np.array([[.96,.04,0],[.01,.95,.04],[.01,.02,.97]]); means=np.array([-1.,0.,1.]); std=np.full(3,.4); p=np.array([1.,0.,0.]); dur=np.tile(.08*.92**np.arange(100),(3,1)); dur/=dur.sum(1,keepdims=True)
    scaler=StandardScaler().fit(np.array([.1,.2,.3])[:,None])
    return DigitalTwin(Equipment('TEST_01','Unit test'),scaler,FixedHMM(a,means,std,p),AdaptiveHMM(a,means,std,p),HSMM(a,means,std,p,durations=dur))

# signals.py
@pytest.mark.parametrize('signal,message',[
    ([],'empty'),(['a','b'],'only numbers'),(None,'list or array'),(5.0,'list or array'),(np.c_[GOOD,GOOD],'one channel'),
    (np.full(4096,np.nan),'no finite'),(np.where(np.arange(4096)%3==0,np.nan,GOOD),'missing or infinite'),(np.full(4096,np.inf),'no finite'),
    (np.zeros(4096),'constant'),(GOOD[:100],'too short'),(GOOD[:2047],'too short')])
def test_invalid_signals(signal,message):
    with pytest.raises(ValueError,match=message): extract_features(signal)

def test_short_gaps_are_filled():
    x=GOOD.copy(); x[[0,10,20,-1]]=np.nan; x[5]=np.inf; x[6]=-np.inf
    clean=clean_signal(x); assert np.isfinite(clean).all() and len(clean)==len(x)
    f=extract_features(x); assert f.shape==(3,11) and np.isfinite(f.to_numpy()).all()

def test_column_vector_and_list_match_1d():
    expected=extract_features(GOOD)
    assert extract_features(GOOD[:,None]).equals(expected); assert extract_features(GOOD.tolist()).equals(expected)

def test_missing_limit_can_be_changed():
    x=np.where(np.arange(100)%4==0,np.nan,np.arange(100.))
    with pytest.raises(ValueError): clean_signal(x)
    assert np.isfinite(clean_signal(x,max_missing=.3)).all()

@pytest.mark.parametrize('fs,cutoff',[(0,5000),(-12000,5000),(12000,0),(12000,-1),(12000,6000),(12000,9000),(np.nan,5000)])
def test_invalid_filter_settings(fs,cutoff):
    with pytest.raises(ValueError,match='cutoff'): filter_signal(GOOD,fs,cutoff)

@pytest.mark.parametrize('size,stride',[(0,1),(-1,1),(8,0),(8,-2),(2.5,1),(8,1.5),(True,1),('8',1)])
def test_invalid_windows(size,stride):
    with pytest.raises(ValueError,match='Positive integer'): list(generate_windows(GOOD,size,stride))

def test_window_edges():
    assert len(list(generate_windows(np.arange(8),8,4)))==1; assert list(generate_windows(np.arange(7),8,4))==[]
    assert len(list(generate_windows(np.arange(10),np.int64(4),np.int64(3))))==3

# data.py
def test_load_vibration_errors(tmp_path):
    with pytest.raises(FileNotFoundError,match='not found'): load_vibration(tmp_path/'missing.mat')
    (tmp_path/'bad.mat').write_bytes(b'not a mat file'*20)
    with pytest.raises(DatasetError,match='not a readable MATLAB file'): load_vibration(tmp_path/'bad.mat')
    (tmp_path/'cut.mat').write_bytes(b'')
    with pytest.raises(DatasetError): load_vibration(tmp_path/'cut.mat')
    savemat(tmp_path/'fan_end.mat',{'X105_FE_time':GOOD[:,None]})
    with pytest.raises(ValueError,match='Drive-end signal missing'): load_vibration(tmp_path/'fan_end.mat')
    savemat(tmp_path/'empty.mat',{'X105_DE_time':np.zeros((0,1))})
    with pytest.raises(ValueError,match='empty'): load_vibration(tmp_path/'empty.mat')

def test_load_vibration_reads_drive_end(tmp_path):
    savemat(tmp_path/'105.mat',{'X105_DE_time':GOOD[:,None],'X105_FE_time':np.zeros((4096,1))})
    x=load_vibration(tmp_path/'105.mat'); assert x.shape==(4096,) and x.dtype==float and np.allclose(x,GOOD)

def test_load_table(tmp_path,monkeypatch):
    monkeypatch.setattr(data,'DATA',tmp_path)
    with pytest.raises(FileNotFoundError): load_table('ims/test1_features.csv')
    (tmp_path/'empty.csv').write_text('')
    with pytest.raises(DatasetError,match='not a valid CSV'): load_table('empty.csv')
    (tmp_path/'header.csv').write_text('rms,bearing\n')
    with pytest.raises(DatasetError,match='no rows'): load_table('header.csv')
    (tmp_path/'ok.csv').write_text(' RMS ,Bearing\n0.1,1\n0.2,1\n')
    assert load_table('ok.csv',['rms','bearing']).shape==(2,2)
    with pytest.raises(DatasetError,match='missing columns: snapshot'): load_table('ok.csv',['rms','snapshot'])

class Response:
    def __init__(self,code,content=b''): self.status_code=code; self.content=content
    def raise_for_status(self):
        if self.status_code>=400: raise requests.HTTPError(f'{self.status_code} error',response=self)

def test_download_failures_are_collected(tmp_path,monkeypatch):
    calls=[]
    def get(url,timeout):
        calls.append(url)
        if url.endswith('a.csv'): raise requests.ConnectionError('offline')
        if url.endswith('b.csv'): return Response(404)
        if url.endswith('c.csv'): return Response(500) if calls.count(url)==1 else Response(200,b'rms,bearing\n0.1,1\n')
        if url.endswith('d.csv'): return Response(200,b'')
        raise AssertionError('existing file downloaded again')
    monkeypatch.setattr(data,'DATA',tmp_path); monkeypatch.setattr(data.requests,'get',get); monkeypatch.setattr(data.time,'sleep',lambda s: None)
    monkeypatch.setattr(data,'SOURCES',{f'x/{n}.csv':f'https://example.org/{n}.csv' for n in 'abcde'})
    (tmp_path/'x').mkdir(); (tmp_path/'x/e.csv').write_text('rms\n1\n')
    with pytest.raises(DatasetError) as error: download_datasets()
    message=str(error.value); assert all(f'x/{n}.csv' in message for n in 'abd') and 'x/c.csv' not in message and '--skip-download' in message
    assert calls.count('https://example.org/a.csv')==3 and calls.count('https://example.org/b.csv')==1 and calls.count('https://example.org/c.csv')==2
    assert sorted(p.name for p in (tmp_path/'x').iterdir())==['c.csv','e.csv']

# twin.py
def test_str_before_and_after_updates(twin):
    assert str(twin)=='TEST_01 | Unit test | Low | Normal | severity: 0.00 | RMS: n/a | observations: 0'
    for rms in np.linspace(.1,.35,60): twin.update(rms)
    s=twin.status(); text=str(twin)
    assert text.startswith('TEST_01 | Unit test | ') and f"| {s['state']} | {s['alert']} |" in text and f"RMS: {s['rms']:.4f}" in text and text.endswith('observations: 60')

@pytest.mark.parametrize('rms',[-0.1,np.nan,np.inf,-np.inf,'abc',None])
def test_invalid_rms_is_rejected(twin,rms):
    with pytest.raises((ValueError,TypeError)): twin.update(rms)
    assert twin.count==0 and twin.history==[] and 'observations: 0' in str(twin)

def test_zero_rms_and_empty_stream(twin):
    assert twin.update(0)['observations']==1; assert list(SensorStream([]))==[]

# api.py
def test_api_rejects_bad_inputs(tmp_path,monkeypatch,twin):
    client=TestClient(api.app); monkeypatch.setattr(api,'MODELS',tmp_path); monkeypatch.setattr(api.service,'twin',None)
    assert client.get('/api/status').status_code==503
    monkeypatch.setattr(api.service,'twin',twin)
    assert client.post('/api/sensor/update',json={'rms':-1}).status_code==422
    assert client.post('/api/sensor/update',json={'rms':'high'}).status_code==422
    assert client.post('/api/sensor/update',json={'rms':.2}).json()['observations']==1
    for samples,message in [([],'empty'),([1.0]*3000,'constant'),(GOOD[:50].tolist(),'too short')]:
        r=client.post('/api/signal/features',json={'samples':samples}); assert r.status_code==422 and message in r.json()['detail']
    assert client.post('/api/signal/features',json={'samples':GOOD.tolist()}).status_code==200
    assert client.get('/api/results/secrets').status_code==404
