from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
ROOT=Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA=ROOT if (ROOT/'AnonDB.csv').exists() else ROOT.parent

def powers(name):
    with zipfile.ZipFile(DATA/name) as z:
        out={}
        for n in z.namelist():
            if n.endswith('.csv') and not n.startswith('__MACOSX/'):
                with z.open(n) as f: d=pd.read_csv(f)
                out[Path(n).name]=(d.V*d.I).max()
        return out
m=pd.read_csv(DATA/'AnonDB.csv'); f=pd.read_csv(DATA/'el_features.csv')
assert f.image_filename.is_unique
f=f[f.status.eq('ok')].set_index('image_filename')
shape=['rel_std','rel_p05','rel_p10','rel_p25','rel_p75','rel_p90','rel_p95','rel_iqr','dark_fraction_50','dark_fraction_70','block_std','block_p10','dark_block_fraction_80','local_residual_std','local_dark_fraction']
compact=['rel_std','rel_p10','rel_iqr','dark_fraction_50','block_std','dark_block_fraction_80','local_residual_std','local_dark_fraction']
for p,c in [('hi','ELHPath'),('lo','ELLPath')]:
    m[p+'_file']=m[c].map(lambda x:Path(x).name if isinstance(x,str) else '')
    m=m.join(f[shape].add_prefix(p+'_'),on=p+'_file')
for c in compact: m['delta_'+c]=m['lo_'+c]-m['hi_'+c]
m['p_measured']=m.IVPath.map(lambda p:Path(p).name).map(powers('IV.zip'))
m['p_reference']=m.RefIVPath.map(lambda p:Path(p).name).map(powers('RefIV.zip'))
m['loss_pct']=100*(1-m.p_measured/m.p_reference)
m['days']=pd.to_numeric(m.Total_Exposure.str.extract(r'(\d+)')[0])
m['model_family']=m.Make.astype(str)+'_'+m.Model.astype(str)
m['same_calibration']=m.RefA.notna() & m.RefRefA.notna() & np.isclose(m.RefA,m.RefRefA,rtol=0,atol=1e-9)
m['post_reference']=pd.to_datetime(m.IV_Date)>pd.to_datetime(m.Ref_IV_Date)
paired=m.dropna(subset=['hi_rel_std','lo_rel_std','loss_pct']).drop_duplicates('IVPath')
post=paired[paired.post_reference]
post=post.copy()
post['calibration_status']=np.where(post.RefA.isna()|post.RefRefA.isna(),'Missing',np.where(post.same_calibration,'Matched','Different'))
d=post[post.same_calibration].reset_index(drop=True)
print('Paired/post/primary/modules:',len(paired),len(post),len(d),d.Mod_ID.nunique(),flush=True)
nums=['days','Module_Area_(cm2)','Nameplate_Isc_(A)','Nameplate_Voc_(V)','Nameplate_Imp_(A)','Nameplate_Vmp_(V)','Nameplate_Pmp_(W)']
cats=['model_family','Cell_Wafer_Type']
allimg=[p+'_'+c for p in ['hi','lo'] for c in shape]
compactimg=[p+'_'+c for p in ['hi','lo'] for c in compact]; deltas=['delta_'+c for c in compact]
sets={'Exposure only':(['days'],[]),'Metadata':(nums,cats),'EL only':(allimg,[]),'EL paired contrast':(compactimg+deltas,[]),'Combined':(nums+allimg,cats),'Combined paired contrast':(nums+compactimg+deltas,cats)}
def prep(n,c):
    tr=[('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),n)]
    if c: tr.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),c))
    return ColumnTransformer(tr)

img=[p+'_'+c for c in compact for p in ['hi','lo','delta']]
models={'Constant median':(['days'],[],'Median'),'Exposure linear':(['days'],[],'Linear'),'Exposure RF':(['days'],[],'RF'),'Metadata RF':(nums,cats,'RF'),'Module EL RF':(img,[],'RF'),'Combined RF':(nums+img,cats,'RF')}
def make(n,c,kind='RF'):
    model={'RF':RandomForestRegressor(n_estimators=25,min_samples_leaf=3,random_state=73,n_jobs=1),'Ridge100':Ridge(alpha=100),'Linear':LinearRegression(),'Median':DummyRegressor(strategy='median')}[kind]
    return Pipeline([('prep',prep(n,c)),('model',model)])
def metrics(y,p):return dict(MAE_pp=mean_absolute_error(y,p),RMSE_pp=np.sqrt(mean_squared_error(y,p)),R2=r2_score(y,p))
results=[];preds=[];folds=[]
post=post.reset_index(drop=True)
assert post.groupby('Mod_ID').model_family.nunique().max()==1
post[['Mod_ID','IVPath','calibration_status','loss_pct','p_reference','p_measured']+nums+cats+img].to_csv(ROOT/'validation_data.csv',index=False)
print(post.groupby('calibration_status').agg(n=('Mod_ID','size'),modules=('Mod_ID','nunique'),families=('model_family','nunique'),mean_loss=('loss_pct','mean')),flush=True)
for subset,data in [('Matched',d),('All post-reference',post)]:
 for scheme,gcol in [('Unseen physical modules','Mod_ID'),('Unseen module models','model_family')]:
    y=data.loss_pct.to_numpy();g=data[gcol].to_numpy();p={k:np.empty(len(data)) for k in [*models,'Hybrid EL Ridge100']};fold=np.zeros(len(data),int)
    for k,(tr,te) in enumerate(GroupKFold(5).split(data,y,g),1):
        assert not set(data.iloc[tr].Mod_ID)&set(data.iloc[te].Mod_ID); assert not set(g[tr])&set(g[te]);fold[te]=k
        for name,(n,c,kind) in models.items():p[name][te]=make(n,c,kind).fit(data.iloc[tr],y[tr]).predict(data.iloc[te])
        inner=np.empty(len(tr))
        for a,b in GroupKFold(4).split(data.iloc[tr],y[tr],g[tr]):inner[b]=make(nums,cats).fit(data.iloc[tr[a]],y[tr[a]]).predict(data.iloc[tr[b]])
        p['Hybrid EL Ridge100'][te]=p['Metadata RF'][te]+make(img,[],'Ridge100').fit(data.iloc[tr],y[tr]-inner).predict(data.iloc[te])
        for name,pr in p.items():folds.append(dict(subset=subset,scheme=scheme,fold=k,n_test=len(te),test_groups=len(set(g[te])),model=name,**metrics(y[te],pr[te])))
    for name,pr in p.items():results.append(dict(subset=subset,scheme=scheme,n=len(data),modules=data.Mod_ID.nunique(),families=data.model_family.nunique(),model=name,**metrics(y,pr)))
    P=data[['Mod_ID','IVPath','model_family','calibration_status','loss_pct']].copy();P['subset']=subset;P['scheme']=scheme;P['fold']=fold
    for name,pr in p.items():P[name]=pr
    preds.append(P);print(subset,scheme,pd.DataFrame(results).tail(len(p))[['model','MAE_pp','R2']].to_string(index=False),flush=True)
R=pd.DataFrame(results);P=pd.concat(preds,ignore_index=True);R.to_csv(ROOT/'validation_metrics.csv',index=False);P.to_csv(ROOT/'validation_predictions.csv',index=False);pd.DataFrame(folds).to_csv(ROOT/'validation_folds.csv',index=False)
rows=[]
for (scheme,cal),s in P[P.subset.eq('All post-reference')].groupby(['scheme','calibration_status']):
 for name in [*models,'Hybrid EL Ridge100']:rows.append(dict(scheme=scheme,calibration_status=cal,n=len(s),model=name,**metrics(s.loss_pct,s[name])))
pd.DataFrame(rows).to_csv(ROOT/'calibration_stratified_metrics.csv',index=False)
rows=[];rng=np.random.default_rng(42)
for (subset,scheme),s in P.groupby(['subset','scheme']):
 g=s.Mod_ID.to_numpy() if scheme=='Unseen physical modules' else s.model_family.to_numpy();ids=np.unique(g);ix=[np.flatnonzero(g==v) for v in ids];sizes=np.array([len(i) for i in ix]);draws=rng.integers(len(ids),size=(5000,len(ids)))
 for name in ['Module EL RF','Combined RF','Hybrid EL Ridge100']:
  diff=np.abs(s.loss_pct.to_numpy()-s[name].to_numpy())-np.abs(s.loss_pct.to_numpy()-s['Metadata RF'].to_numpy());sums=np.array([diff[i].sum() for i in ix]);v=sums[draws].sum(1)/sizes[draws].sum(1)
  rows.append(dict(subset=subset,scheme=scheme,model=name,reference='Metadata RF',difference_pp=diff.mean(),low_95=np.quantile(v,.025),high_95=np.quantile(v,.975)))
pd.DataFrame(rows).to_csv(ROOT/'validation_bootstrap.csv',index=False)
