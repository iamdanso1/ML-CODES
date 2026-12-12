#!/usr/bin/env python3
"""Build an information-set-transparent EIA daily ULSD proxy benchmark.

Inputs
------
1) EIA/FRED daily CSV with DATE and DDFUELUSGULF columns.
2) npa_windows_wide.csv produced by the audited NPA ETL pipeline.

The proxy uses each NPA pricing-window EIA daily mean (USD/gal), converts it
using the matching workbook GHS/USD rate, and adds one constant margin fitted
as the mean NPA-minus-proxy-cost residual on training windows only.
"""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

GAL_TO_L = 3.785411784
TRAIN_START = pd.Timestamp('2012-02-01')
TRAIN_END = pd.Timestamp('2024-08-31')
HOLDOUT_START = pd.Timestamp('2024-09-01')
HOLDOUT_END = pd.Timestamp('2026-08-31')

def eia_window(effective_date):
    d = pd.Timestamp(effective_date)
    if d.day == 1:
        prev = d - pd.DateOffset(months=1)
        return prev.replace(day=12), prev.replace(day=26)
    if d.day == 16:
        prev = d - pd.DateOffset(months=1)
        return prev.replace(day=27), d.replace(day=11)
    raise ValueError(f'Expected NPA effective date on day 1 or 16, got {d.date()}')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--eia-csv',required=True)
    ap.add_argument('--npa-windows',required=True)
    ap.add_argument('--outdir',default='outputs/eia_proxy')
    args=ap.parse_args()
    out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    eia=pd.read_csv(args.eia_csv)
    date_col=next((c for c in eia.columns if c.strip().upper() in ('DATE','DAY','PERIOD')),None)
    value_col=next((c for c in eia.columns if c.strip().upper() in ('DDFUELUSGULF','VALUE','DIESEL_GULF')),None)
    if date_col is None or value_col is None:
        raise ValueError('EIA CSV must contain DATE and DDFUELUSGULF (or VALUE) columns')
    eia=eia[[date_col,value_col]].copy()
    eia.columns=['date','usd_per_gallon']
    eia['date']=pd.to_datetime(eia['date'],errors='coerce')
    eia['usd_per_gallon']=pd.to_numeric(eia['usd_per_gallon'],errors='coerce')
    eia=eia.dropna().drop_duplicates('date').sort_values('date').set_index('date')
    npa=pd.read_csv(args.npa_windows,parse_dates=['date'])
    npa=npa[['date','AGO_MINES_EXP_price','fx_ghs_usd']].copy()
    npa['target_ghs_l']=npa['AGO_MINES_EXP_price']*npa['fx_ghs_usd']
    rows=[]
    for r in npa.itertuples(index=False):
        if pd.isna(r.target_ghs_l) or pd.isna(r.fx_ghs_usd) or r.fx_ghs_usd<=0:
            continue
        start,end=eia_window(r.date)
        obs=eia.loc[(eia.index>=start)&(eia.index<=end),'usd_per_gallon']
        if obs.empty:
            continue
        mean_usd_gal=float(obs.mean())
        proxy_cost=mean_usd_gal/GAL_TO_L*float(r.fx_ghs_usd)
        rows.append({'effective_date':r.date,'month':r.date.to_period('M').to_timestamp('M'),
                     'window_start':start,'window_end':end,'eia_daily_mean_usd_gal':mean_usd_gal,
                     'eia_n_daily':int(obs.count()),'fx_ghs_usd':float(r.fx_ghs_usd),
                     'npa_target_ghs_l':float(r.target_ghs_l),'proxy_cost_ghs_l':proxy_cost})
    w=pd.DataFrame(rows).sort_values('effective_date')
    if w.empty: raise RuntimeError('No pricing windows matched EIA daily data')
    w['split']=np.where(w['effective_date'].between(TRAIN_START,TRAIN_END),'train',
                np.where(w['effective_date'].between(HOLDOUT_START,HOLDOUT_END),'holdout','other'))
    train=w[w.split.eq('train')]
    if train.empty: raise RuntimeError('No training windows found')
    margin=float((train['npa_target_ghs_l']-train['proxy_cost_ghs_l']).mean())
    w['fitted_margin_ghs_l']=margin
    w['proxy_forecast_ghs_l']=w['proxy_cost_ghs_l']+margin
    w.to_csv(out/'eia_window_means.csv',index=False)
    monthly=w[w.split.isin(['train','holdout'])].groupby(['month','split'],as_index=False).agg(
        actual=('npa_target_ghs_l','mean'),proxy=('proxy_forecast_ghs_l','mean'),
        proxy_cost=('proxy_cost_ghs_l','mean'),n_windows=('effective_date','count'),
        mean_eia_usd_gal=('eia_daily_mean_usd_gal','mean'))
    monthly.to_csv(out/'eia_proxy_monthly.csv',index=False)
    h=monthly[monthly.split.eq('holdout')].sort_values('month').copy()
    # random walk is the previous month's observed target; for first holdout month use Aug 2024
    all_monthly=monthly.sort_values('month').set_index('month')
    h['random_walk']=all_monthly['actual'].shift(1).reindex(h['month']).to_numpy()
    metrics={}
    for name,col in [('EIA proxy','proxy'),('Random walk','random_walk')]:
        metrics[name]={'RMSE_GHS_L':float(np.sqrt(mean_squared_error(h.actual,h[col]))),
                       'MAE_GHS_L':float(mean_absolute_error(h.actual,h[col])),
                       'MAPE_pct':float(mean_absolute_percentage_error(h.actual,h[col])*100)}
    metrics['margin_fit_GHS_L']=margin
    metrics['n_training_windows']=int(len(train))
    metrics['n_holdout_windows']=int(len(w[w.split.eq('holdout')]))
    metrics['n_holdout_months']=int(len(h))
    metrics['unit_conversion']='USD/gal divided by 3.785411784 = USD/L; multiplied by workbook GHS/USD; plus training-window mean margin (GHS/L).'
    metrics['benchmark_caveat']='Proxy only: EIA U.S. Gulf Coast ULSD is not Platts ULSD 10ppmS FOB Rotterdam and no product-specific Mines/Rig mapping is assumed.'
    h.to_csv(out/'eia_proxy_holdout_predictions.csv',index=False)
    (out/'eia_proxy_metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
