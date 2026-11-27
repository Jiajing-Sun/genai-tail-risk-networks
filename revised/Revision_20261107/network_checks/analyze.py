"""Post-review, frozen checks of quantile specificity and diagnostic invariance.

All output is isolated here. Original code, histories and saved results are read only.
The time-reversal control reverses all ten assets together within each 168-hour
observed block. It exactly preserves all six conventional statistics used here:
marginal quantiles, within-path ACF and squared ACF, contemporaneous correlations,
and the portfolio sums over non-overlapping 1/24/168-hour horizons. It changes the
ordering relevant to predetermined covariates; it is NOT a contemporaneous-copula
intervention. Both networks use the same usable row count and segment convention.
All sixteen dates are included, not selected by the observed result.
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
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import sys, json, pickle, time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
import netlib as NL
import diagnostics as DG
from run_refit import window, paths_to_panel
from evaluate_networks import TEST_DATES, load_refit

def fit_cached(key,x,seg,tau):
    f=HERE/'networks'/f'{key}.npz'
    f.parent.mkdir(exist_ok=True)
    if f.exists():
        with np.load(f) as z: return {k:z[k] for k in z.files}
    n=NL.estimate_network(x,seg,tau=tau)
    np.savez_compressed(f,**n)
    return n

def main():
    design={
      'registered_before_new_results':'2026-11-07',
      'dates':TEST_DATES,'quantiles':[0.05,0.5,0.95],
      'control':'joint within-week reversal, all assets reversed together',
      'interpretation':'exploratory; diagnostic invariance versus ordering of the 24-hour conditioning history',
      'sign_baseline':'all off-diagonal coefficients positive',
      'limits':'not a calibrated significance test; no isolation of contemporaneous downside copula',
    }
    f=HERE/'design.json'
    if not f.exists(): f.write_text(json.dumps(design,indent=2))
    rows=[]; rev=[]; gaps=[]; inclusion=[]
    for d in TEST_DATES:
        t=time.time()
        ref,res=load_refit('conf',d)
        x,seg,scale,cols,_=window('conf',d)
        W05=ref['obs']['W']
        scores=NL.node_scores(W05)[0]
        rank=NL.rank_nodes(W05)
        boots=np.stack([n['W'] for n in ref['mbb_nets']])
        bs=np.stack([NL.node_scores(w)[0] for w in boots])
        r3,r4=rank[2:4]
        fixed_gap=bs[:,r3]-bs[:,r4]
        gaps.append(dict(date=d,third_asset=cols[r3],fourth_asset=cols[r4],
            observed_gap=scores[r3]-scores[r4],gap_boot_q025=np.quantile(fixed_gap,.025),
            gap_boot_q975=np.quantile(fixed_gap,.975),bootstrap_gap_nonpositive_share=np.mean(fixed_gap<=0),
            B=len(boots)))
        itop=np.zeros((len(boots),len(cols)))
        for b,w in enumerate(boots): itop[b,NL.rank_nodes(w)[:3]]=1
        for i,c in enumerate(cols):
            inclusion.append(dict(date=d,asset=c,inclusion_frequency=itop[:,i].mean(),
                                  observed_rank=rank.index(i)+1,B=len(boots)))
        off=~np.eye(len(cols),dtype=bool)
        for tau in (.05,.5,.95):
            n=ref['obs'] if tau==.05 else fit_cached(f'{d}_observed_tau{tau}',x,seg,tau)
            W=n['W']
            rows.append(dict(date=d,tau=tau,comparison='observed_vs_tau05',
                n_obs=int(n['n_obs']),all_positive_sign_agreement=np.mean(W[off]>0),
                **DG.net_discrepancy(W,W05)))
        O=DG.observed_paths(x,seg)
        R=O[:,::-1,:].copy()
        so=DG.panel_stats(O,scale,DG.benchmark_portfolios(len(cols)))
        sr=DG.panel_stats(R,scale,DG.benchmark_portfolios(len(cols)))
        disc=DG.stat_discrepancy(sr,so)
        assert max(abs(disc[k]) for k in ('D_quantile','D_acf','D_acf2','D_corr','D_VaR','D_ES'))<1e-10,disc
        xo,sg=paths_to_panel(O);xr,srsg=paths_to_panel(R)
        for tau in (.05,.5,.95):
            a=fit_cached(f'{d}_blocks_forward_tau{tau}',xo,sg,tau)
            b=fit_cached(f'{d}_blocks_reverse_tau{tau}',xr,srsg,tau)
            assert a['n_obs']==b['n_obs']==len(O)*144
            rev.append(dict(date=d,tau=tau,n_obs=int(a['n_obs']),weeks=len(O),
                            **disc,**DG.net_discrepancy(b['W'],a['W'])))
        pd.DataFrame(rows).to_csv(HERE/'quantile_specificity.csv',index=False)
        pd.DataFrame(rev).to_csv(HERE/'reversal_control.csv',index=False)
        pd.DataFrame(gaps).to_csv(HERE/'third_fourth_gaps.csv',index=False)
        pd.DataFrame(inclusion).to_csv(HERE/'asset_inclusion.csv',index=False)
        print(d,'seconds',round(time.time()-t,2),flush=True)
    summarize()

def summarize():
    q=pd.read_csv(HERE/'quantile_specificity.csv');r=pd.read_csv(HERE/'reversal_control.csv')
    gaps=pd.read_csv(HERE/'third_fourth_gaps.csv').to_dict('records')
    design=json.loads((HERE/'design.json').read_text())
    assert len(q)==48 and len(r)==48 and len(gaps)==16
    summary={
       'quantile_means':q.groupby('tau')[['N_top3','N_spearman','N_fro','all_positive_sign_agreement']].mean().reset_index().to_dict('records'),
       'reversal_means':r.groupby('tau')[['N_top3','N_spearman','N_fro']].mean().reset_index().to_dict('records'),
       'reversal_changed_top3':r.assign(changed=r.N_top3<3).groupby('tau').changed.sum().to_dict(),
       'max_six_stat_difference':r[['D_quantile','D_acf','D_acf2','D_corr','D_VaR','D_ES']].abs().max().max(),
       'gap_intervals_containing_zero':int(sum(v['gap_boot_q025']<=0<=v['gap_boot_q975'] for v in gaps)),
       'limitations':design['limits'],
    }
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':
    if '--summary-only' in sys.argv:summarize()
    else:main()
