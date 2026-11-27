"""Post-review matched-duration, long-lag and ex-ante regime checks.

Quarter-before versus quarter-after networks use the same training24month scale
and exactly the same usable row count. Conditional MBB references vary block
length84/168/336 on four preselected January refits,100draws each. This is a
stationary-history approximation, not proof that the cryptocurrency history is
stationary. Regime labels use only lagged90day volatility and a pretest cutoff.
"""

# Anonymous-package adaptation: only input locations/defaults are changed.
import os as _archive_os
import sys as _archive_sys
from pathlib import Path as _ArchivePath
_archive_sys.dont_write_bytecode = True
_archive_root = next(p for p in _ArchivePath(__file__).resolve().parents
                     if (p / "code/revision_archive_paths.py").is_file())
_archive_sys.path.insert(0, str(_archive_root / "code"))
from revision_archive_paths import refits as _archive_refits, corrected_outputs as _archive_outputs, legacy_outputs as _archive_legacy, relative_source as _archive_relative
_archive_os.environ.setdefault("REFITS_DIR", str(_archive_refits()))
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import sys,json,time,pickle
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import netlib as NL
import diagnostics as DG
from run_refit import window
from evaluate_networks import TEST_DATES,load_refit
from gens_classic import valid_runs

def cached(key,x,sg,n):
    f=HERE/'networks'/f'{key}.npz';f.parent.mkdir(exist_ok=True)
    if f.exists():
        with np.load(f) as z:return z['W']
    out=NL.estimate_network(x,sg,n_max=n);assert out['n_obs']==n
    np.savez_compressed(f,**out);return out['W']

def acf(x,sg,lag,square):
    v=x.mean(1);v=v*v if square else v
    good=np.isfinite(v)&(sg>=0);mu=v[good].mean()
    ids=np.arange(lag,len(x));ok=(sg[ids]==sg[ids-lag])&(sg[ids]>=0)
    a=v[ids[ok]]-mu;b=v[ids[ok]-lag]-mu
    return float(np.mean(a*b)/np.var(v[good])),len(a)

def main():
    HERE.mkdir(exist_ok=True)
    spec=HERE/'design.json'
    if not spec.exists():spec.write_text(json.dumps({'date':'2026-11-07','dates':TEST_DATES,
      'matched_networks':'previous3months and following3months, firstcommon numbereligible rows, samepre-refit24month asset scales',
      'bootstrap_dates':[d for d in TEST_DATES if '-01-' in d],'B':100,'block_hours':[84,168,336],
      'long_lags':[24,72,168,336,672],
      'regime':'pre-refit90day hourly equalweight market volatility vs median of monthly pretest90day volatilities April2020--December2021; frozenpostreview; descriptiveregimeES',
      'limitations':'futurequarter networks are ex post only; MBB reference assumes locallystationaryhistory; all16windows overlap; weeklyDDPMpaths do not identify persistence beyond168hours'},indent=2))
    raw=pd.read_pickle(ROOT/'data'/'processed'/'ret_1h_conf.pkl')
    short=[];lags=[];bands=[]
    for d in TEST_DATES:
        d0=pd.Timestamp(d,tz='UTC');ref,_=load_refit('conf',d)
        x,sg,scale,cols,_=window('conf',d)
        samples=[]
        for a,b in [(d0-pd.DateOffset(months=3),d0),(d0,d0+pd.DateOffset(months=3))]:
            rr=raw.loc[(raw.index>=a)&(raw.index<b)]
            comp=rr.notna().all(axis=1).values;xx=rr.values/scale;xx[~comp]=np.nan
            ss=NL.segments_from_index(comp);n=len(NL.build_design(xx,ss)[0]);samples.append((xx,ss,n))
        n=min(s[2] for s in samples)
        wp=cached(f'{d}_past_matched',samples[0][0],samples[0][1],n)
        wf=cached(f'{d}_future_matched',samples[1][0],samples[1][1],n)
        short.append(dict(date=d,n_used=n,past_eligible=samples[0][2],future_eligible=samples[1][2],
            **DG.net_discrepancy(wf,wp)))
        for lag in (24,72,168,336,672):
            for squared in (False,True):
                v,count=acf(x,sg,lag,squared)
                lags.append(dict(date=d,lag_hours=lag,squared=squared,acf=v,pairs=count))
        pd.DataFrame(short).to_csv(HERE/'matched_quarters.csv',index=False)
        pd.DataFrame(lags).to_csv(HERE/'long_lag_dependence.csv',index=False)
        print('matched',d,n,flush=True)
    # One anticipatory state variable fixedusingpre-testinformation; no testoutcome
    # selects thethreshold. Oldprespecifiedhighvolthreshold remains unchanged.
    def vol(t):
        z=raw.loc[(raw.index>=t-pd.Timedelta(days=90))&(raw.index<t)].dropna().mean(axis=1)
        return float(z.std(ddof=1)*np.sqrt(365.25*24))
    dates=pd.date_range('2020-04-01','2021-12-01',freq='MS',tz='UTC')
    values=[vol(t) for t in dates];cut=float(np.median(values))
    rr=[dict(date=d,lagged90day_vol=vol(pd.Timestamp(d,tz='UTC')),cutoff=cut) for d in TEST_DATES]
    for r in rr:r['state']='above_pretest_median' if r['lagged90day_vol']>=cut else 'below_pretest_median'
    pd.DataFrame(rr).to_csv(HERE/'exante_regimes.csv',index=False)
    losses=pd.read_csv(ROOT/'Revision_20261107'/'es_precision'/'daily_losses_riskmatched.csv',index_col=0,parse_dates=True)
    starts=losses.index-pd.Timedelta(days=1)
    quarter=starts.to_period('Q').start_time.tz_localize('UTC')
    labels={pd.Timestamp(r['date'],tz='UTC'):r['state'] for r in rr}
    state=pd.Series([labels[t] for t in quarter],index=losses.index)
    er=[]
    for label in sorted(set(state)):
        q=losses.loc[state==label]
        for name in q:
            a=q[name].to_numpy();thr=np.quantile(a,.95);tail=a[a>=thr]
            er.append(dict(state=label,strategy=name,days=len(a),quarters=sum(r['state']==label for r in rr),
                tail_days=len(tail),es95_pct=tail.mean()*100,threshold_pct=thr*100))
    pd.DataFrame(er).to_csv(HERE/'regime_es.csv',index=False)
    # Existing24monthhistorical observations sampled under each blocklength;
    # shortnetworktargets remain exactlymatched in effective rows.
    for d in [d for d in TEST_DATES if '-01-' in d]:
        x,sg,_,_,_=window('conf',d);n=next(z['n_used'] for z in short if z['date']==d)
        runs=valid_runs(sg)
        for H in (84,168,336):
            rng=np.random.default_rng(207130+int(d[:4])+H);ok=np.where(runs>=H)[0]
            K=int(np.ceil(n/(H-24)));ws=[]
            for b in range(100):
                starts=rng.choice(ok,size=K,replace=True)
                p=np.stack([x[s:s+H] for s in starts]);xx=p.reshape(-1,10);ss=np.repeat(np.arange(K),H)
                ws.append(cached(f'{d}_MBB{H}_{b:03d}',xx,ss,n))
                if b%20==19:print('block',d,H,b+1,flush=True)
            met=pd.DataFrame([DG.net_discrepancy(ws[i],ws[j]) for i in range(100) for j in range(i+1,100)])
            bands.append(dict(date=d,block_hours=H,draws=100,recombined_pairs=len(met),
                mean_top3=met.N_top3.mean(),mean_spearman=met.N_spearman.mean(),
                fro_q95=met.N_fro.quantile(.95),spearman_q05=met.N_spearman.quantile(.05)))
            pd.DataFrame(bands).to_csv(HERE/'block_sensitivity.csv',index=False)
    print('complete',flush=True)
if __name__=='__main__':main()
