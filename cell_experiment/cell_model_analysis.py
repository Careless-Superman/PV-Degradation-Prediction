from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
ROOT=Path(__file__).resolve().parent
D=pd.read_csv(ROOT/'primary_model_data.csv'); M=pd.read_csv(ROOT/'AnonDB.csv'); F=pd.read_csv(ROOT/'el_cell_features.csv'); assert F.image_filename.is_unique
D=D.merge(M.drop_duplicates('IVPath')[['IVPath','ELHPath','ELLPath']],on='IVPath',validate='one_to_one'); assert len(D)==233
F=F[F.status=='ok'].set_index('image_filename'); assert len(F)==1216
cell=['cell_rel_std','cell_rel_p10','cell_dark_frac_80','cell_worst3_mean','cell_neighbor_mean','cell_within_range_p90','cell_within_dark_p90','cell_coarse_dark_max']
qc=['grid_rows','grid_cols','grid_low_confidence','cell_saturation_max']
for p,c in [('hi','ELHPath'),('lo','ELLPath')]:
 D[p+'_file']=D[c].map(lambda v:Path(v).name); D=D.join(F[cell+qc].add_prefix(p+'_'),on=p+'_file')
for c in cell: D['delta_'+c]=D['lo_'+c]-D['hi_'+c]
D['grid_mismatch']=(D.hi_grid_rows!=D.lo_grid_rows)|(D.hi_grid_cols!=D.lo_grid_cols)
D['grid_flag']=(D.hi_grid_low_confidence==1)|(D.lo_grid_low_confidence==1)
D['saturation_flag']=(D.hi_cell_saturation_max>.01)|(D.lo_cell_saturation_max>.01)
D['strict_qc']=~(D.grid_mismatch|D.grid_flag|D.saturation_flag)
assert D[[p+'_'+c for c in cell for p in ['hi','lo','delta']]].notna().all().all()
print('Primary QC',D[['grid_mismatch','grid_flag','saturation_flag','strict_qc']].sum().to_dict(), 'strict modules',D[D.strict_qc].Mod_ID.nunique(),flush=True)
D.to_csv(ROOT/'cell_model_data.csv',index=False)
nums=['days','Module_Area_(cm2)','Nameplate_Isc_(A)','Nameplate_Voc_(V)','Nameplate_Imp_(A)','Nameplate_Vmp_(V)','Nameplate_Pmp_(W)']; cats=['model_family','Cell_Wafer_Type']
compact=['rel_std','rel_p10','rel_iqr','dark_fraction_50','block_std','dark_block_fraction_80','local_residual_std','local_dark_fraction']
img=[p+'_'+c for c in compact for p in ['hi','lo','delta']]; ci=[p+'_'+c for c in cell for p in ['hi','lo','delta']]
def rf():return RandomForestRegressor(n_estimators=25,min_samples_leaf=3,random_state=73,n_jobs=1)
def make(n,c=[],ridge=None):
 t=[('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),n)]
 if c:t.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),c))
 return Pipeline([('prep',ColumnTransformer(t)),('model',rf() if ridge is None else Ridge(alpha=ridge))])
models={'Metadata RF':(nums,cats),'Module EL RF':(img,[]),'Cell EL RF':(ci,[]),'Module + cell EL RF':(img+ci,[]),'Metadata + cell RF':(nums+ci,cats),'Metadata + both EL RF':(nums+img+ci,cats)}
allmet=[]; allpred=[]; allfold=[]; imps=[]; bs=[]
for subset,data in [('Primary all',D),('Strict QC',D[D.strict_qc])]:
 data=data.reset_index(drop=True); y=data.loss_pct.to_numpy(); g=data.Mod_ID.to_numpy(); fold=np.zeros(len(data),int)
 pred={k:np.empty(len(data)) for k in [*models,'Hybrid cell Ridge 100','Hybrid both Ridge 100']}
 for k,(tr,te) in enumerate(GroupKFold(5).split(data,y,g),1):
  assert not set(g[tr])&set(g[te]); fold[te]=k
  for name,(n,c) in models.items():
   model=make(n,c).fit(data.iloc[tr],y[tr]); pred[name][te]=model.predict(data.iloc[te]);
   if name=='Cell EL RF' and subset=='Primary all':
    X=data.iloc[te].copy(); base=mean_absolute_error(y[te],pred[name][te]); rng=np.random.default_rng(100+k)
    for f in cell:
     cols=[p+'_'+f for p in ['hi','lo','delta']]; v=[]
     for rep in range(5):
      xp=X.copy();xp[cols]=X[cols].to_numpy()[rng.permutation(len(te))];v.append(mean_absolute_error(y[te],model.predict(xp))-base)
     imps.append({'fold':k,'feature':f,'n':len(te),'MAE_increase_pp':np.mean(v)})
  inner=np.empty(len(tr))
  for a,b in GroupKFold(4).split(data.iloc[tr],y[tr],g[tr]):inner[b]=make(nums,cats).fit(data.iloc[tr[a]],y[tr[a]]).predict(data.iloc[tr[b]])
  for name,cols in [('Hybrid cell Ridge 100',ci),('Hybrid both Ridge 100',img+ci)]:
   model=make(cols,ridge=100).fit(data.iloc[tr],y[tr]-inner);pred[name][te]=pred['Metadata RF'][te]+model.predict(data.iloc[te])
  for name,p in pred.items():allfold.append({'subset':subset,'fold':k,'model':name,'MAE_pp':mean_absolute_error(y[te],p[te])})
  print(subset,'fold',k,flush=True)
 for name,p in pred.items():allmet.append({'subset':subset,'n':len(data),'modules':len(np.unique(g)),'model':name,'MAE_pp':mean_absolute_error(y,p),'RMSE_pp':np.sqrt(mean_squared_error(y,p)),'R2':r2_score(y,p)})
 P=data[['Mod_ID','IVPath','loss_pct','strict_qc']].copy();P['subset']=subset;P['fold']=fold
 for name,p in pred.items():P[name]=p
 allpred.append(P)
 rng=np.random.default_rng(123); ids=np.unique(g); ix=[np.flatnonzero(g==v) for v in ids]; sizes=np.array([len(i) for i in ix]); draws=rng.integers(len(ids),size=(3000,len(ids)))
 for name,ref in [('Cell EL RF','Module EL RF'),('Module + cell EL RF','Module EL RF'),('Hybrid cell Ridge 100','Metadata RF'),('Hybrid both Ridge 100','Metadata RF'),('Metadata + cell RF','Metadata RF')]:
  diff=np.abs(y-pred[name])-np.abs(y-pred[ref]); sums=np.array([diff[i].sum() for i in ix]); v=sums[draws].sum(1)/sizes[draws].sum(1);bs.append({'subset':subset,'model':name,'reference':ref,'difference_pp':diff.mean(),'low':np.quantile(v,.025),'high':np.quantile(v,.975)})
pd.DataFrame(allmet).to_csv(ROOT/'cell_model_comparison.csv',index=False);pd.concat(allpred).to_csv(ROOT/'cell_predictions.csv',index=False);pd.DataFrame(allfold).to_csv(ROOT/'fold_results.csv',index=False);pd.DataFrame(bs).to_csv(ROOT/'paired_bootstrap.csv',index=False)
I=pd.DataFrame(imps);I.to_csv(ROOT/'cell_importance_folds.csv',index=False);I['weighted']=I.n*I.MAE_increase_pp; S=I.groupby('feature').agg(weighted=('weighted','sum'),n=('n','sum'),positive_folds=('MAE_increase_pp',lambda x:(x>0).sum())).reset_index();S['MAE_increase_pp']=S.weighted/S.n;S=S.drop(columns=['weighted','n']).sort_values('MAE_increase_pp',ascending=False);S.to_csv(ROOT/'cell_importance.csv',index=False)
print(pd.DataFrame(allmet).to_string(index=False));print(pd.DataFrame(bs).to_string(index=False));print(S.to_string(index=False))
