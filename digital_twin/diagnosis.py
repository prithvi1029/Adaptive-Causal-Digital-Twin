import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score,recall_score,precision_score
from statsmodels.tsa.ar_model import AutoReg
from .config import MODELS,RESULTS
FEATURES=['Air temperature K','Process temperature K','Rotational speed rpm','Torque Nm','Tool wear min']

def train_ar(health):
    if len(health)<=50: raise ValueError('Insufficient IMS observations')
    model=AutoReg(health[:50],lags=5).fit()
    pred=np.array([model.params[0]+model.params[1:]@health[i-5:i][::-1] for i in range(50,len(health))])
    residual=health[50:]-pred
    pd.DataFrame(dict(actual=health[50:],prediction=pred,ar_residual=residual,absolute_residual=np.abs(residual))).to_csv(RESULTS/'ims_ar_features.csv',index=False)
    joblib.dump(model,MODELS/'ar_model.pkl')

def train_classifiers(data):
    from xgboost import XGBClassifier
    data=data.copy(); data.columns=data.columns.str.replace(r'[\[\]<>]','',regex=True).str.strip()
    data=data.dropna(subset=FEATURES+['Machine failure'])
    xtr,xte,ytr,yte=train_test_split(data[FEATURES],data['Machine failure'],test_size=.3,stratify=data['Machine failure'],random_state=42)
    models={'Random Forest':RandomForestClassifier(n_estimators=100,class_weight='balanced',random_state=42,n_jobs=-1),'XGBoost':XGBClassifier(n_estimators=100,max_depth=5,learning_rate=.1,scale_pos_weight=(ytr==0).sum()/(ytr==1).sum(),random_state=42,n_jobs=2,eval_metric='logloss')}
    rows=[]
    for name,model in models.items():
        model.fit(xtr,ytr); p=model.predict(xte)
        rows.append(dict(Model=name,Accuracy=accuracy_score(yte,p),F1=f1_score(yte,p,zero_division=0),Recall=recall_score(yte,p,zero_division=0),Precision=precision_score(yte,p,zero_division=0)))
    joblib.dump(models,MODELS/'classifiers.pkl')
    pd.DataFrame(rows).to_csv(RESULTS/'classification_results.csv',index=False)
    import shap
    explanation=shap.TreeExplainer(models['XGBoost'])(xte.iloc[:500])
    pd.DataFrame(dict(feature=FEATURES,mean_abs_shap=np.abs(explanation.values).mean(axis=0))).to_csv(RESULTS/'shap_importance.csv',index=False)
