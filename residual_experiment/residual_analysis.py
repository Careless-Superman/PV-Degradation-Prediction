from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
D=pd.read_csv(ROOT/'primary_model_data.csv')
y=D.loss_pct.to_numpy(); groups=D.Mod_ID.to_numpy()
nums=['days','Module_Area_(cm2)','Nameplate_Isc_(A)','Nameplate_Voc_(V)','Nameplate_Imp_(A)','Nameplate_Vmp_(V)','Nameplate_Pmp_(W)']
cats=['model_family','Cell_Wafer_Type']
compact=['rel_std','rel_p10','rel_iqr','dark_fraction_50','block_std','dark_block_fraction_80','local_residual_std','local_dark_fraction']
img=[p+'_'+c for c in compact for p in ['hi','lo','delta']]
family={c:[p+'_'+c for p in ['hi','lo','delta']] for c in compact}
def rf():
    return RandomForestRegressor(n_estimators=25,min_samples_leaf=3,random_state=73,n_jobs=1)
def meta():
    return Pipeline([('prep',ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cats)])),('model',rf())])
def correction(kind):
    model=Ridge(alpha=float(kind.split()[-1])) if kind.startswith('Ridge') else rf()
    return Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',model)])
models=['Metadata RF','EL only RF','Hybrid Ridge 10','Hybrid Ridge 100','Hybrid RF']
pred={k:np.empty(len(D)) for k in models}; fold=np.zeros(len(D),int); imp=[]; fold_rows=[]
for k,(tr,te) in enumerate(GroupKFold(5).split(D,y,groups),1):
    assert not set(groups[tr])&set(groups[te]); fold[te]=k

    inner=np.empty(len(tr))
    for a,b in GroupKFold(4).split(D.iloc[tr],y[tr],groups[tr]):
        m=meta().fit(D.iloc[tr[a]],y[tr[a]])
        inner[b]=m.predict(D.iloc[tr[b]])
    r=y[tr]-inner
    baseline=meta().fit(D.iloc[tr],y[tr]); bpred=baseline.predict(D.iloc[te]); pred['Metadata RF'][te]=bpred
    standalone=correction('RF').fit(D.iloc[tr][img],y[tr]); pred['EL only RF'][te]=standalone.predict(D.iloc[te][img])
    fitted={'EL only RF':(standalone,np.zeros(len(te)))}
    for kind in ['Ridge 10','Ridge 100','RF']:
        model=correction(kind).fit(D.iloc[tr][img],r)
        name='Hybrid '+kind; pred[name][te]=bpred+model.predict(D.iloc[te][img]); fitted[name]=(model,bpred)

    rng=np.random.default_rng(100+k); X=D.iloc[te][img].reset_index(drop=True)
    for name,(model,offset) in fitted.items():
        err=mean_absolute_error(y[te],pred[name][te])
        for f,cols in family.items():
            changes=[]
            for rep in range(8):
                xp=X.copy(); xp[cols]=X[cols].to_numpy()[rng.permutation(len(te))]
                changes.append(mean_absolute_error(y[te],offset+model.predict(xp))-err)
            imp.append({'model':name,'fold':k,'feature_family':f,'n_test':len(te),'MAE_increase_pp':np.mean(changes)})
    for name in models:
        fold_rows.append({'fold':k,'model':name,'n_test':len(te),'MAE_pp':mean_absolute_error(y[te],pred[name][te])})
    print('Completed fold',k,flush=True)
metrics=[]
for name,p in pred.items():
    metrics.append({'model':name,'MAE_pp':mean_absolute_error(y,p),'RMSE_pp':np.sqrt(mean_squared_error(y,p)),'R2':r2_score(y,p)})
metrics=pd.DataFrame(metrics); metrics.to_csv(ROOT/'residual_model_comparison.csv',index=False)
P=D[['Mod_ID','IVPath','model_family','days','loss_pct']].copy();P['fold']=fold
for name,p in pred.items():P[name]=p
P['metadata_residual']=y-pred['Metadata RF'];P.to_csv(ROOT/'residual_predictions.csv',index=False)
pd.DataFrame(fold_rows).to_csv(ROOT/'residual_fold_results.csv',index=False)
I=pd.DataFrame(imp);I.to_csv(ROOT/'permutation_by_fold.csv',index=False)
I['weighted']=I.MAE_increase_pp*I.n_test
S=I.groupby(['model','feature_family']).agg(weighted=('weighted','sum'),n=('n_test','sum'),positive_folds=('MAE_increase_pp',lambda x:(x>0).sum())).reset_index();S['MAE_increase_pp']=S.weighted/S.n
S=S.drop(columns=['weighted','n']).sort_values(['model','MAE_increase_pp'],ascending=[True,False]);S.to_csv(ROOT/'permutation_importance.csv',index=False)
A=pd.DataFrame([{'feature':c,'rho_loss':spearmanr(D[c],y).statistic,'rho_metadata_residual':spearmanr(D[c],P.metadata_residual).statistic} for c in img]);A.to_csv(ROOT/'feature_associations.csv',index=False)

rng=np.random.default_rng(42); ids=np.unique(groups); index=[np.flatnonzero(groups==g) for g in ids]; B=[]
for name in models[2:]:
    diff=np.abs(y-pred[name])-np.abs(y-pred['Metadata RF']); sums=np.array([diff[i].sum() for i in index]); sizes=np.array([len(i) for i in index]); draws=rng.integers(len(ids),size=(3000,len(ids))); v=sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    B.append({'model':name,'MAE_difference_pp':diff.mean(),'bootstrap_2.5%':np.quantile(v,.025),'bootstrap_97.5%':np.quantile(v,.975)})
pd.DataFrame(B).to_csv(ROOT/'paired_bootstrap.csv',index=False)
print(metrics.to_string(index=False)); print(pd.DataFrame(B).to_string(index=False));print(S.to_string(index=False));print(A.reindex(A.rho_metadata_residual.abs().sort_values(ascending=False).index).head(10).to_string(index=False))
