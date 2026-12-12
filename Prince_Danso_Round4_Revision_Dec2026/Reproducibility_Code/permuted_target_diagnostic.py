"""Fixed-hyperparameter permuted-training-target diagnostic for the primary series.
The 24-month holdout and feature matrix are left unchanged; only the training
log-return target is permuted. This is a supplementary falsification check,
not a full hyperparameter-search permutation test.
"""
from pathlib import Path
import sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import npa_etl, forecasting as fc
warnings.filterwarnings('ignore')
panel=npa_etl.build_panel(ROOT/'data'); monthly=panel['monthly'].copy(); windows=panel['wide'].copy()
for p in ['ATK','MGO_FOREIGN','AGO_MINES_EXP']:
    col=p+'_price'
    if col in windows.columns:
        converted=p.replace('_EXP','')+'_ghs'
        windows[converted]=windows[col]*windows['fx_ghs_usd']
        monthly[converted]=windows[converted].resample('ME').mean().reindex(monthly.index)
target='AGO_MINES_ghs'; market=['fx_ghs_usd','ATK_price','MGO_FOREIGN_price','AGO_MINES_EXP_price','RFO_price']
own=[c for c in npa_etl.product_columns(monthly.columns,'AGO_MINES_EXP') if c!=target]
exog=list(dict.fromkeys(own+[c for c in market if c!=target]))
frame=fc.prepare_series(monthly,target,exog)
spec=fc.FeatureSpec(target=target,exog=[c for c in frame.columns if c!=target],lags=(1,2,3,6,12),roll_windows=(3,6,12),exog_lags=(1,2,3),add_calendar=True,add_fourier=2)
f=fc.make_features(frame,spec).dropna(); test_start=pd.Timestamp('2024-09-30')
train=f.index<test_start; test=f.index>=test_start; features=fc.feature_columns(f)
Xtr=f.loc[train,features]; Xte=f.loc[test,features]; rtr=f.loc[train,'r']; ytrue=f.loc[test,'y'].to_numpy(); prev=f.loc[test,'y_lag1'].to_numpy()
params={'n_estimators':300,'min_samples_split':2,'min_samples_leaf':8,'max_features':0.8,'max_depth':12,'bootstrap':True,'n_jobs':1,'random_state':42}
# Correctly aligned comparator.
rf=RandomForestRegressor(**params).fit(Xtr,rtr)
correct=prev*np.exp(rf.predict(Xte)); correct_rmse=float(np.sqrt(np.mean((correct-ytrue)**2)))
rows=[]
for seed in range(42,62):
    yperm=pd.Series(np.random.default_rng(seed).permutation(rtr.to_numpy()),index=rtr.index)
    model=RandomForestRegressor(**params).fit(Xtr,yperm)
    pred=prev*np.exp(model.predict(Xte)); rmse=float(np.sqrt(np.mean((pred-ytrue)**2)))
    rows.append({'permutation_seed':seed,'holdout_RMSE_GHS_L':rmse})
res=pd.DataFrame(rows);res.to_csv(ROOT/'outputs'/'tables'/'permuted_target_diagnostic.csv',index=False)
count=int((res.holdout_RMSE_GHS_L<=correct_rmse).sum())
pval=(1+count)/(1+len(res))
summary={'correctly_aligned_RMSE':correct_rmse,'permutations':len(res),'permuted_mean_RMSE':float(res.holdout_RMSE_GHS_L.mean()),'permuted_median_RMSE':float(res.holdout_RMSE_GHS_L.median()),'permuted_min_RMSE':float(res.holdout_RMSE_GHS_L.min()),'permuted_max_RMSE':float(res.holdout_RMSE_GHS_L.max()),'permutations_at_or_below_correct':count,'plus_one_one_sided_p':pval}
pd.DataFrame([summary]).to_csv(ROOT/'outputs'/'tables'/'permuted_target_diagnostic_summary.csv',index=False)
print(summary)
