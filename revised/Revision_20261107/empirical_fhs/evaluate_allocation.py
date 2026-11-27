"""Read frozen FHS fits; apply the unchanged primary allocation and audited precision."""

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
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,json,pickle,hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'Revision_20261107/es_precision'))
import analyze as A
bt,nl=A.bt,A.nl

def main():
    missing=[str(HERE/str(d.date())/f'network_{p}.npz') for d in A.DATES for p in range(10)
             if not (HERE/str(d.date())/f'network_{p}.npz').exists()]
    if missing:raise RuntimeError(f'FHS allocation awaits {len(missing)} network checkpoints; first: {missing[0]}')
    ret=A.read_pickle('data/processed/ret_1h_conf.pkl');archive=A.read_pickle('outputs/allocation_conf.pkl')
    A.SOURCES.add(ROOT/'data/processed/close_1h_conf.pkl');hourly=bt.holding_returns('conf')
    weights={name:{} for name in ['HN','FHS']};target_rows=[];covs={}
    for d in A.DATES:
        date=str(d.date());ref=A.read_pickle(Path('outputs/refits/conf')/date/'reference.pkl')
        assert list(ref['cols'])==list(ret.columns)
        mats=[]
        for p in range(10):
            f=HERE/date/f'network_{p}.npz';A.SOURCES.add(f)
            with np.load(f) as z:
                assert int(z['n_obs'])==ref['n_eff'];mats.append(z['W'])
        for name,W in [('HN',ref['obs']['W']),('FHS',np.mean(mats,axis=0))]:
            top=nl.rank_nodes(W)[:3];weights[name][d]=bt.target_weights(top,10)
            row=dict(refit_date=date,strategy=name,selected=' '.join(ref['cols'][i] for i in top))
            row.update({'weight_'+asset:float(w) for asset,w in zip(ref['cols'],weights[name][d])});target_rows.append(row)
        trailing=ret.loc[(ret.index>=d-pd.Timedelta(hours=2160))&(ret.index<d)].dropna()
        covs[d]=np.cov(trailing.to_numpy().T)
    outcomes=[];precision=[];exposures=[];checks=[]
    for variant in ['main','riskmatched']:
        loss={}
        for name in ['HN','FHS']:
            schedule={};scales=[]
            for d,w in weights[name].items():
                hn=weights['HN'][d];S=covs[d]
                k=np.sqrt(hn@S@hn/(w@S@w)) if variant=='riskmatched' else 1.
                schedule[d]=w*k;scales.append(k)
                exposures.append(dict(variant=variant,strategy=name,refit_date=str(d.date()),scale=k,risky_target=k,cash_target=1-k))
            nav,turn=bt.run(schedule,hourly,lag_h=1,cost_bp=0.)
            audited,lev,cash=A.audit_path(schedule,hourly)
            np.testing.assert_allclose(nav,audited,atol=1e-12,rtol=1e-10)
            loss[name]=bt.daily_losses(nav)
            if name=='HN':np.testing.assert_allclose(loss[name],archive['losses'][variant]['HN'],atol=1e-12,rtol=1e-10)
            result=bt.summary(nav,turn)
            result.update(variant=variant,strategy=name,scale_min=min(scales),scale_max=max(scales),
                borrowing_targets=sum(s>1+1e-12 for s in scales),max_drifting_risky_gross=float(lev.max()),
                changed_refits_vs_HN=sum(not np.array_equal(weights[name][d],weights['HN'][d]) for d in A.DATES))
            outcomes.append(result)
            checks.append(dict(variant=variant,strategy=name,max_abs_nav_reconstruction_difference=float(np.max(np.abs(nav-audited)))))
        frame=pd.DataFrame(loss);assert len(frame)==1461 and not frame.isna().any().any()
        frame.to_csv(HERE/f'daily_losses_{variant}.csv',index_label='loss_interval_end_utc')
        a=frame.to_numpy();point=100*(A.es_columns(a)[1]-A.es_columns(a)[0])
        for row in outcomes:
            if row['variant']==variant:row['ES_difference_vs_HN_pp']=0. if row['strategy']=='HN' else point
        periods=(frame.index-pd.Timedelta(days=1)).tz_localize(None).to_period('Q')
        quarters=[np.flatnonzero(periods==q) for q in periods.unique()]
        for scheme,seed in [(('daily_stationary',20),75120),(('quarter_circular_blocks',2),75202)]:
            draws=A.draws(a,quarters,scheme,4000,seed)[:,0]
            lo,hi=np.quantile(draws,[.025,.975])
            precision.append(dict(variant=variant,scheme=scheme[0],block_length=scheme[1],draws=4000,seed=seed,
                ES_difference_pp=point,percentile_lo_pp=lo,percentile_hi_pp=hi,bootstrap_sd_pp=draws.std(ddof=1)))
    for filename,rows in [('allocation_outcomes.csv',outcomes),('allocation_precision.csv',precision),
        ('allocation_target_weights.csv',target_rows),('allocation_exposures.csv',exposures),('allocation_reconstruction_checks.csv',checks)]:
        pd.DataFrame(rows).to_csv(HERE/filename,index=False)
    (HERE/'allocation_metadata.json').write_text(json.dumps(dict(
        status='post-review FHS baseline; primary score, aggregation, allocation and risk-matching rules unchanged',
        sample='16 refits,10 generated panels each,1461 daily losses',costs='zero transaction costs; zero cash/borrowing interest',
        precision='paired conditional percentile intervals,4000draws; no refitting uncertainty; common daily or wholequarter indices',
        source_files=[dict(path=str(_archive_relative(p)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(A.SOURCES)]),indent=2)+'\n')
    print(pd.DataFrame(outcomes)[['variant','strategy','ES95_daily_pct','ann_vol_pct','avg_turnover','ES_difference_vs_HN_pp']].to_string(index=False))
if __name__=='__main__':main()
