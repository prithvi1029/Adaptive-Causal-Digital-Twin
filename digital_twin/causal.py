import numpy as np
import pandas as pd
import networkx as nx
from scipy.special import expit
from .config import RESULTS,MODELS

def causal_experiment(n=10000):
    from dowhy import CausalModel
    rng=np.random.default_rng(42); load=rng.random(n); lub=rng.random(n); tn=rng.normal(0,.05,n); dn=rng.normal(0,.08,n); noise=rng.normal(0,.06,n)
    temp=.3+.6*load-.3*lub+tn; deg=np.clip(.15+.35*load+.4*temp-.2*lub+dn,0,1); vibration=deg+rng.normal(0,.05,n); maint=rng.binomial(1,expit(-2+3*deg+1.2*load))
    def next_deg(m): return np.clip(deg+.15*load-.35*m+noise,0,1)
    nxt=next_deg(maint); risk=expit(-5+8*nxt); failure=rng.binomial(1,risk)
    data=pd.DataFrame(dict(Load=load,Lubrication=lub,Temperature=temp,Degradation=deg,Vibration=vibration,Maintenance=maint,Next_Degradation=nxt,Failure=failure,RUL=20000*(1-nxt)))
    dag=nx.DiGraph([('Load','Temperature'),('Lubrication','Temperature'),('Load','Degradation'),('Temperature','Degradation'),('Lubrication','Degradation'),('Degradation','Vibration'),('Degradation','Maintenance'),('Load','Maintenance'),('Degradation','Next_Degradation'),('Load','Next_Degradation'),('Maintenance','Next_Degradation'),('Next_Degradation','Failure'),('Next_Degradation','RUL')]); nx.write_graphml(dag,MODELS/'causal_graph.graphml')
    a,b=next_deg(0),next_deg(1); true=[np.mean(b-a),np.mean(expit(-5+8*b)-expit(-5+8*a)),np.mean(20000*(a-b))]; rows=[]
    for outcome,truth in zip(['Next_Degradation','Failure','RUL'],true):
        model=CausalModel(data=data,treatment='Maintenance',outcome=outcome,graph=dag); estimand=model.identify_effect(); effect=model.estimate_effect(estimand,method_name='backdoor.linear_regression',target_units='ate'); rows.append(dict(outcome=outcome,estimate=float(effect.value),true_simulated_effect=truth))
        if outcome=='Next_Degradation':
            for method in ['random_common_cause','placebo_treatment_refuter']:
                ref=model.refute_estimate(estimand,effect,method_name=method,num_simulations=10); (RESULTS/f'{method}.txt').write_text(str(ref))
    def intervene(l,u,cooling=0): return np.clip(.15+.35*l+.4*(.3+.6*l-.3*u+tn-cooling)-.2*u+dn,0,1)
    ranking=pd.DataFrame([dict(intervention=k,reduction=float(np.mean(deg-v))) for k,v in [('Reduce load 50%',intervene(load*.5,lub)),('Improve lubrication',intervene(load,np.ones(n))),('Reduce temperature',intervene(load,lub,.2))]]).sort_values('reduction',ascending=False)
    i=np.argmax(a); counter=pd.DataFrame([dict(scenario=k,degradation=v,failure_risk=expit(-5+8*v),rul_proxy=20000*(1-v)) for k,v in [('No maintenance',a[i]),('Maintenance',b[i])]])
    for name,df in [('synthetic_causal_data',data),('causal_effect_results',pd.DataFrame(rows)),('causal_root_cause_results',ranking),('counterfactual_results',counter)]: df.to_csv(RESULTS/f'{name}.csv',index=False)
