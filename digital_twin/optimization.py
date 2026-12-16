from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit

@dataclass
class MaintenanceStrategy:
    score:float
    index:int
    def __lt__(self,other): return self.score<other.score

class MaintenanceOptimizer:
    def __init__(self,belief,budget=30,max_risk=.35):
        self.belief=np.asarray(belief,dtype=float); self.belief/=self.belief.sum(); self.budget=budget; self.max_risk=max_risk
    def outcomes(self,x):
        repair,reduce,lube=np.atleast_2d(x).T; load=.8*(1-reduce); dl=load-.8; du=.6*lube; dt=.6*dl-.3*du
        deg=np.clip(np.array([.15,.5,.85])[None,:]+(.35*dl+.4*dt-.2*du+.15*load-.35*repair)[:,None],0,1)
        risk=expit(-5+8*deg)@self.belief; expected=deg@self.belief; cost=25*repair+15*reduce+8*lube
        return np.column_stack([cost+100*risk,4*repair+.5*lube+12*risk,20000*(1-expected),risk,cost,expected])
    def optimize(self,generations=150):
        from pymoo.core.problem import Problem
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.optimize import minimize
        parent=self
        class ProblemImpl(Problem):
            def __init__(self): super().__init__(n_var=3,n_obj=3,n_ieq_constr=2,xl=np.zeros(3),xu=np.array([1,.5,1]))
            def _evaluate(self,x,out,*args,**kwargs):
                y=parent.outcomes(x); out['F']=y[:,:3]*[1,1,-1]; out['G']=np.column_stack([y[:,4]-parent.budget,y[:,3]-parent.max_risk])
        result=minimize(ProblemImpl(),NSGA2(pop_size=100,eliminate_duplicates=True),('n_gen',generations),seed=42,verbose=False)
        if result.X is None: raise ValueError('No feasible maintenance scenario')
        x=np.atleast_2d(result.X); y=self.outcomes(x); f=y[:,:3]*[1,1,-1]; scores=((f-f.min(0))/np.maximum(np.ptp(f,axis=0),1e-10))@[.4,.3,.3]
        df=pd.DataFrame(np.column_stack([x,y,scores]),columns=['repair_intensity','load_reduction','lubrication_improvement','total_cost','downtime_hours','rul_proxy_seconds','failure_risk','maintenance_cost','expected_degradation','score']); best=min(MaintenanceStrategy(s,i) for i,s in enumerate(scores)); return df,df.iloc[best.index].to_dict()
