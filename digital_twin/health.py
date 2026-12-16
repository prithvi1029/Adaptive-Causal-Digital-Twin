from abc import ABC,abstractmethod
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

def normalize_log(logp):
    score=logsumexp(logp); return np.exp(logp-score),float(score)

class HealthModel(ABC):
    @abstractmethod
    def update(self,z): ...
    @abstractmethod
    def forecast(self,horizon=30): ...

class FixedHMM(HealthModel):
    def __init__(self,transition,means,std,belief):
        self.transition=np.array(transition,dtype=float); self.means=np.array(means); self.std=np.maximum(std,1e-10); self.belief=np.array(belief,dtype=float)
    def update(self,z):
        self.belief,score=normalize_log(np.log(np.maximum(self.belief@self.transition,1e-300))+norm.logpdf(z,self.means,self.std)); return score
    def forecast(self,horizon=30):
        p=self.belief.copy(); rows=[]
        for _ in range(horizon):
            p=p@self.transition; rows.append(p.copy())
        return np.array(rows)

class AdaptiveHMM(FixedHMM):
    def __init__(self,*args,forgetting=.995,prior=100):
        super().__init__(*args); self.forgetting=forgetting; self.counts=prior*self.transition+1e-6
    def update(self,z):
        log_joint=np.log(np.maximum(self.belief[:,None],1e-300))+np.log(np.maximum(self.transition,1e-300))+norm.logpdf(z,self.means,self.std)[None,:]
        joint,score=normalize_log(log_joint); self.belief=joint.sum(axis=0)
        self.counts=self.forgetting*self.counts+joint; self.transition=self.counts/self.counts.sum(axis=1,keepdims=True); return score

class HSMM(FixedHMM):
    def __init__(self,*args,durations):
        super().__init__(*args); self.durations=np.asarray(durations); self.joint=self.belief[:,None]*self.durations
        np.fill_diagonal(self.transition,0); self.transition+=1e-8*(1-np.eye(len(self.belief))); self.transition/=self.transition.sum(axis=1,keepdims=True)
    def advance(self,p):
        q=np.zeros_like(p); q[:,:-1]=p[:,1:]; q+=(p[:,0]@self.transition)[:,None]*self.durations; return q
    def update(self,z):
        self.joint,score=normalize_log(np.log(np.maximum(self.advance(self.joint),1e-300))+norm.logpdf(z,self.means,self.std)[:,None]); self.belief=self.joint.sum(axis=1); return score
    def forecast(self,horizon=30):
        p=self.joint.copy(); rows=[]
        for _ in range(horizon):
            p=self.advance(p); rows.append(p.sum(axis=1))
        return np.array(rows)
    @property
    def remaining_duration(self): return float(np.sum(self.joint*np.arange(1,self.joint.shape[1]+1)))

def fit_health(health):
    from hmmlearn.hmm import GaussianHMM
    health=np.asarray(health).reshape(-1,1); n=int(.7*len(health)); scaler=StandardScaler().fit(health[:n]); z=scaler.transform(health).ravel()
    gmm=GaussianMixture(n_components=3,covariance_type='diag',reg_covar=1e-5,random_state=42).fit(z[:n,None])
    hmm=GaussianHMM(n_components=3,covariance_type='diag',n_iter=200,min_covar=1e-4,random_state=42,init_params='st'); hmm.means_=gmm.means_.copy(); hmm.covars_=gmm.covariances_.copy(); hmm.fit(z[:n,None])
    order=np.argsort(hmm.means_.ravel()); a=hmm.transmat_[np.ix_(order,order)]; means=hmm.means_.ravel()[order]; std=np.sqrt(hmm.covars_.ravel()[order]); start=hmm.startprob_[order]
    fixed=FixedHMM(a,means,std,start); fixed.belief,_=normalize_log(np.log(np.maximum(start,1e-300))+norm.logpdf(z[0],means,std)); states=[np.argmax(fixed.belief)]
    for obs in z[1:n]: fixed.update(obs); states.append(np.argmax(fixed.belief))
    runs=[]; s=states[0]; d=0
    for state in states:
        if state!=s: runs.append((s,d)); s=state; d=0
        d+=1
    runs.append((s,d)); duration=np.zeros((3,100))
    for s in range(3):
        ds=[d for st,d in runs[1:-1] if st==s]
        if ds:
            counts=np.full(100,.01)
            for d in ds: counts[min(d,100)-1]+=1
        else:
            p=np.clip(1-a[s,s],1e-4,1); counts=p*(1-p)**np.arange(100); counts[-1]+=(1-p)**100
        duration[s]=counts/counts.sum()
    adaptive=AdaptiveHMM(a,means,std,fixed.belief.copy()); hsmm=HSMM(a,means,std,start,durations=duration)
    hsmm.joint,_=normalize_log(np.log(np.maximum(hsmm.joint,1e-300))+norm.logpdf(z[0],means,std)[:,None]); hsmm.belief=hsmm.joint.sum(axis=1)
    for obs in z[1:n]: hsmm.update(obs)
    return scaler, fixed, adaptive, hsmm,n,gmm,hmm
