from dataclasses import dataclass
from collections import deque
from copy import deepcopy
import numpy as np

@dataclass
class Equipment:
    equipment_id:str='IMS_Virtual_Equipment_01'
    source:str='Recorded NASA IMS replay'

class SensorStream:
    def __init__(self,observations): self.queue=deque(observations)
    def __iter__(self): return self
    def __next__(self):
        if not self.queue: raise StopIteration
        return self.queue.popleft()

class DigitalTwin:
    def __init__(self,equipment,scaler,fixed,adaptive,hsmm):
        self.equipment=equipment; self.scaler=scaler; self.models={'Fixed HMM':fixed,'Adaptive HMM':adaptive,'HSMM':hsmm}; self.latest_rms=None; self.count=0; self.history=[]
    def update(self,rms):
        rms=float(rms)
        if not np.isfinite(rms) or rms<0: raise ValueError('RMS must be finite and nonnegative')
        z=self.scaler.transform([[rms]])[0,0]; self.latest_rms=rms; self.count+=1
        scores={name:model.update(z) for name,model in self.models.items()}; status=self.status(); self.history.append({**status,**{name+' log score':score for name,score in scores.items()}}); return status
    def status(self):
        p=self.models['Adaptive HMM'].belief; severity=float(p@[0,.5,1]); states=['Low','Medium','High']
        return dict(equipment_id=self.equipment.equipment_id,source=self.equipment.source,rms=self.latest_rms,state=states[np.argmax(p)],probabilities=p.tolist(),severity=severity,uncertainty=float(-np.sum(p*np.log(np.maximum(p,1e-300)))),alert='Critical' if severity>=.8 else 'Warning' if severity>=.5 else 'Normal',observations=self.count,expected_state_duration=self.models['HSMM'].remaining_duration)
    def __str__(self):
        s=self.status(); rms='n/a' if s['rms'] is None else f"{s['rms']:.4f}"
        return f"{s['equipment_id']} | {s['source']} | {s['state']} | {s['alert']} | severity: {s['severity']:.2f} | RMS: {rms} | observations: {s['observations']}"
    def forecast(self,horizon=30): return {name:model.forecast(horizon).tolist() for name,model in self.models.items()}
    def clone(self): return deepcopy(self)
