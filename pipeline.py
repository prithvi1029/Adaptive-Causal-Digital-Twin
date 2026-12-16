import argparse
import joblib
import numpy as np
import pandas as pd
from digital_twin.config import DATA,MODELS,RESULTS
from digital_twin.health import fit_health,FixedHMM,AdaptiveHMM,HSMM
from digital_twin.twin import DigitalTwin,Equipment,SensorStream
from sklearn.preprocessing import StandardScaler

def demo():
    # Synthetic observations; not an experimental model or real equipment.
    rng=np.random.default_rng(42); scaler=StandardScaler().fit(np.array([.1,.2,.3])[:,None]); a=np.array([[.96,.04,0],[.01,.95,.04],[.01,.02,.97]]); means=np.array([-1.,0.,1.]); std=np.full(3,.4); p=np.array([1.,0.,0.]); dur=np.tile(.08*.92**np.arange(100),(3,1)); dur/=dur.sum(1,keepdims=True)
    twin=DigitalTwin(Equipment('DEMO_01','Synthetic demonstration'),scaler,FixedHMM(a,means,std,p),AdaptiveHMM(a,means,std,p),HSMM(a,means,std,p,durations=dur))
    replay=np.maximum(.1+np.linspace(0,.2,180)+rng.normal(0,.015,180),0)
    joblib.dump(twin,MODELS/'initial_twin.pkl'); pd.DataFrame({'rms':replay}).to_csv(RESULTS/'replay.csv',index=False)
    for obs in SensorStream(replay): twin.update(obs)
    joblib.dump(twin,MODELS/'digital_twin.pkl'); pd.DataFrame(twin.history).to_csv(RESULTS/'monitoring.csv',index=False)

def train(skip_download=False,epochs=10):
    from digital_twin.data import download_datasets,load_table,load_vibration
    from digital_twin.signals import extract_features
    from digital_twin.diagnosis import train_ar,train_classifiers
    from digital_twin.prognosis import train_rul
    from digital_twin.causal import causal_experiment
    from digital_twin.optimization import MaintenanceOptimizer
    if not skip_download: download_datasets()
    extract_features(load_vibration(DATA/'cwru/105.mat')).to_csv(RESULTS/'cwru_features.csv',index=False)
    ims=load_table('ims/test1_features.csv',['rms']); col=next(c for c in ims if 'rms' in c.lower()); health=pd.to_numeric(ims[col],errors='coerce').replace([np.inf,-np.inf],np.nan).ffill().dropna().to_numpy(); train_ar(health)
    scaler,fixed,adaptive,hsmm,n,gmm,hmm=fit_health(health); twin=DigitalTwin(Equipment(),scaler,fixed,adaptive,hsmm); joblib.dump(twin,MODELS/'initial_twin.pkl'); pd.DataFrame({'rms':health[n:]}).to_csv(RESULTS/'replay.csv',index=False)
    for obs in SensorStream(health[n:]): twin.update(obs)
    joblib.dump(twin,MODELS/'digital_twin.pkl'); joblib.dump(gmm,MODELS/'gmm.pkl'); joblib.dump(hmm,MODELS/'hmm.pkl'); history=pd.DataFrame(twin.history); history.to_csv(RESULTS/'monitoring.csv',index=False); history.filter(like='log score').mean().rename('mean_log_score').to_csv(RESULTS/'stochastic_comparison.csv'); train_classifiers(load_table('ai4i/ai4i.csv',['Machine failure'])); train_rul(load_table('femto/femto_features.csv',['group','axis','bearing','snapshot']),epochs); causal_experiment(); df,best=MaintenanceOptimizer(twin.models['Adaptive HMM'].belief.copy()).optimize(); df.to_csv(RESULTS/'pareto.csv',index=False); pd.DataFrame([best]).to_csv(RESULTS/'recommendation.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--skip-download',action='store_true'); p.add_argument('--epochs',type=int,default=10); args=p.parse_args(); demo() if args.demo else train(args.skip_download,args.epochs)
