import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error
import joblib
from .config import MODELS,RESULTS
FEATURES=['rms','kurtosis_pearson','skewness','variance','peak2peak']
class RULModel(nn.Module):
    def __init__(self,kind='LSTM',input_size=5):
        super().__init__(); self.recurrent=(nn.LSTM if kind=='LSTM' else nn.GRU)(input_size,32,batch_first=True); self.fc=nn.Linear(32,1)
    def forward(self,x): return self.fc(self.recurrent(x)[0][:,-1,:])

def sequences(data,window=20):
    x=[]; y=[]; ids=[]
    for bearing,g in data.groupby('bearing'):
        g=g.sort_values('snapshot'); v=g[FEATURES].to_numpy(); t=g.RUL.to_numpy(); steps=g.snapshot.to_numpy()
        for i in range(len(g)-window+1):
            if np.all(np.diff(steps[i:i+window])==1): x.append(v[i:i+window]); y.append(t[i+window-1]); ids.append(bearing)
    if not x: raise ValueError('No contiguous sequences')
    return torch.tensor(np.array(x),dtype=torch.float32),torch.tensor(y,dtype=torch.float32).reshape(-1,1),ids

def train_rul(data,epochs=10):
    torch.manual_seed(42); data=data.copy(); data.columns=data.columns.str.strip().str.lower(); data=data[(data.group.astype(str).str.strip().str.lower()=='learning_set')&(data.axis.astype(str).str.strip().str.upper()=='H')].copy()
    for col in ['snapshot']+FEATURES: data[col]=pd.to_numeric(data[col],errors='coerce')
    data=data.replace([np.inf,-np.inf],np.nan).dropna(subset=['snapshot','bearing']); data['RUL']=(data.groupby('bearing').snapshot.transform('max')-data.snapshot)*10; data=data.dropna(subset=FEATURES)
    if data.duplicated(['bearing','snapshot']).any(): raise ValueError('Duplicate snapshots')
    train,test=train_test_split(data.bearing.unique(),test_size=.3,random_state=42); tr=data[data.bearing.isin(train)].copy(); te=data[data.bearing.isin(test)].copy()
    scaler=StandardScaler().fit(tr[FEATURES]); tr[FEATURES]=scaler.transform(tr[FEATURES]); te[FEATURES]=scaler.transform(te[FEATURES]); scale=max(float(tr.RUL.max()),1); tr.RUL/=scale; te.RUL/=scale
    x,y,_=sequences(tr); xt,yt,ids=sequences(te); actual=yt.numpy().ravel()*scale; predictions={'Median Baseline':np.full(len(actual),np.median(y.numpy())*scale)}
    loader=DataLoader(TensorDataset(x,y),batch_size=64,shuffle=True); history=[]
    for kind in ['LSTM','GRU']:
        model=RULModel(kind); opt=torch.optim.Adam(model.parameters(),lr=.001)
        for epoch in range(epochs):
            model.train(); total=0
            for xb,yb in loader:
                opt.zero_grad(); loss=nn.functional.mse_loss(model(xb),yb); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step(); total+=loss.item()*len(xb)
            history.append(dict(model=kind,epoch=epoch+1,loss=total/len(x)))
        model.eval()
        with torch.no_grad(): predictions[kind]=np.maximum(np.concatenate([model(b).numpy().ravel() for b in xt.split(256)])*scale,0)
        torch.save(model.state_dict(),MODELS/f'{kind.lower()}.pt')
    joblib.dump(dict(scaler=scaler,scale=scale,features=FEATURES,train_bearings=train,test_bearings=test),MODELS/'rul_config.pkl')
    pd.DataFrame([dict(Model=k,MAE=mean_absolute_error(actual,v),RMSE=np.sqrt(mean_squared_error(actual,v))) for k,v in predictions.items()]).to_csv(RESULTS/'rul_results.csv',index=False)
    pd.DataFrame(dict(bearing=ids,actual=actual,**predictions)).to_csv(RESULTS/'rul_predictions.csv',index=False); pd.DataFrame(history).to_csv(RESULTS/'training_history.csv',index=False)
