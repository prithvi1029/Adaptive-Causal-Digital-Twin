from threading import RLock
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from .config import MODELS,RESULTS
from .optimization import MaintenanceOptimizer
from .signals import extract_features

class SensorInput(BaseModel):
    rms:float=Field(ge=0,allow_inf_nan=False)
class SignalInput(BaseModel):
    samples:list[float]
class MachineInput(BaseModel):
    air_temperature:float
    process_temperature:float
    rotational_speed:float
    torque:float
    tool_wear:float
class RULInput(BaseModel):
    sequence:list[list[float]]

class TwinService:
    def __init__(self): self.lock=RLock(); self.twin=None; self.cursor=0
    def get(self):
        if self.twin is None:
            path=MODELS/'initial_twin.pkl'
            if not path.exists(): raise HTTPException(503,'Run python pipeline.py --demo or train first')
            self.twin=joblib.load(path)
        return self.twin
    def status(self):
        with self.lock: return self.get().status()
    def update(self,rms):
        with self.lock: return self.get().update(rms)
    def step(self):
        with self.lock:
            self.get(); values=pd.read_csv(RESULTS/'replay.csv').rms
            if self.cursor>=len(values): return {'finished':True,**self.status()}
            status=self.update(values.iloc[self.cursor]); self.cursor+=1; return {'finished':False,**status}
    def reset(self):
        with self.lock: self.twin=None; self.cursor=0; return self.status()
    def forecast(self):
        with self.lock: return self.get().forecast()
    def optimize(self):
        with self.lock: belief=self.get().models['Adaptive HMM'].belief.copy()
        df,best=MaintenanceOptimizer(belief).optimize(); return {'basis':'Synthetic scenario, not validated industrial advice','recommendation':best,'pareto':df.to_dict('records')}

service=TwinService(); app=FastAPI(title='Causal Digital Twin')
@app.get('/api/status')
def status(): return service.status()
@app.post('/api/sensor/update')
def update(data:SensorInput): return service.update(data.rms)
@app.post('/api/replay/step')
def step(): return service.step()
@app.post('/api/replay/reset')
def reset(): return service.reset()
@app.get('/api/health/forecast')
def forecast(): return service.forecast()
@app.post('/api/maintenance/optimize')
def optimize():
    try: return service.optimize()
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
@app.post('/api/signal/features')
def features(data:SignalInput):
    try: return extract_features(data.samples).to_dict('records')
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
@app.post('/api/diagnosis/predict')
def predict(data:MachineInput):
    from .diagnosis import FEATURES
    path=MODELS/'classifiers.pkl'
    if not path.exists(): raise HTTPException(503,'Train real dataset models first')
    x=pd.DataFrame([[data.air_temperature,data.process_temperature,data.rotational_speed,data.torque,data.tool_wear]],columns=FEATURES)
    return {k:float(m.predict_proba(x)[0,1]) for k,m in joblib.load(path).items()}
@app.post('/api/prognosis/rul')
def rul(data:RULInput):
    import torch
    from .prognosis import RULModel
    path=MODELS/'rul_config.pkl'
    if not path.exists(): raise HTTPException(503,'Train FEMTO models first')
    x=np.asarray(data.sequence,dtype=float)
    if x.shape!=(20,5) or not np.isfinite(x).all(): raise HTTPException(422,'Expected finite 20 x 5 FEMTO features')
    cfg=joblib.load(path); x=cfg['scaler'].transform(pd.DataFrame(x,columns=cfg['features'])); out={}
    for kind in ['LSTM','GRU']:
        model=RULModel(kind); model.load_state_dict(torch.load(MODELS/f'{kind.lower()}.pt',map_location='cpu',weights_only=True)); model.eval()
        with torch.no_grad(): out[kind]=max(0,float(model(torch.tensor(x[None],dtype=torch.float32)).item()*cfg['scale']))
    return out
@app.get('/api/results/{name}')
def results(name:str):
    allowed={'classification_results','shap_importance','rul_results','causal_effect_results','causal_root_cause_results','counterfactual_results','stochastic_comparison','recommendation'}
    if name not in allowed: raise HTTPException(404,'Unknown result')
    path=RESULTS/f'{name}.csv'
    if not path.exists(): raise HTTPException(404,'Run training first')
    return pd.read_csv(path).replace({np.nan:None}).to_dict('records')
