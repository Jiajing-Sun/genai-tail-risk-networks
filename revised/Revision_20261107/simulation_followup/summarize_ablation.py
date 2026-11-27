"""Report only complete 5-panel ablation cells; quantify four-rep MC limits."""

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
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
import netlib as NL
import backtest as BT

def es(x):
    return np.mean(x[x>=np.quantile(x,.95)])
def main():
    reference=pickle.loads((ROOT/'outputs/simulation/reference_T0.pkl').read_bytes())
    daily=reference['daily'].astype(float);oracle=NL.rank_nodes(reference['W'])[:3];wo=BT.target_weights(oracle,10)
    rows=[];complete=[]
    for rep in range(4):
        for margin in ('student','empirical'):
            for copula in ('t','empirical'):
                paths=[HERE/f'ablation_rep{rep}_{margin}_{copula}_panel{p}.npz' for p in range(5)]
                if not all(p.exists() for p in paths):continue
                ws=[];times=[]
                for p in paths:
                    with np.load(p) as z:
                        assert int(z['n_obs'])==17496
                        ws.append(z['W']);times.append(float(z['seconds']))
                wbar=np.mean(ws,axis=0);top=NL.rank_nodes(wbar)[:3];w=BT.target_weights(top,10)
                complete.append(dict(rep=rep,margin=margin,copula=copula,network_fit_seconds=sum(times)))
                for accounting,scale in [('additive',1),('compounded_log_wealth',.005),('compounded_log_wealth',.01),('compounded_log_wealth',.02)]:
                    if accounting=='additive':
                        outcome=es(-(daily@w));base=es(-(daily@wo))
                    else:
                        outcome=es(-logsumexp(daily*scale+np.log(w),axis=1));base=es(-logsumexp(daily*scale+np.log(wo),axis=1))
                    rows.append(dict(rep=rep,margin=margin,copula=copula,accounting=accounting,hourly_scale=scale,
                        top3=' '.join(map(str,sorted(top))),overlap=len(set(top)&set(oracle)),recovery=int(set(top)==set(oracle)),
                        spearman=stats.spearmanr(NL.node_scores(wbar)[0],NL.node_scores(reference['W'])[0]).statistic,
                        ES_excess_relative_pct=100*(outcome/base-1)))
    pd.DataFrame(complete).to_csv(HERE/'ablation_completion.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(HERE/'ablation_outcomes.csv',index=False)
    summaries=[]
    for key,g in df.groupby(['margin','copula','accounting','hourly_scale']):
        n=len(g);success=int(g.recovery.sum());ci=stats.binomtest(success,n).proportion_ci(.95,method='exact')
        mean=g.ES_excess_relative_pct.mean();se=g.ES_excess_relative_pct.std(ddof=1)/np.sqrt(n)
        summaries.append(dict(zip(['margin','copula','accounting','hourly_scale'],key))|dict(replications=n,
            recovery_count=success,recovery_rate=success/n,recovery_exact_lo=ci.low,recovery_exact_hi=ci.high,
            mean_overlap=g.overlap.mean(),mean_spearman=g.spearman.mean(),mean_ES_excess_relative_pct=mean,
            ES_excess_mc_se=se,ES_excess_t_lo=mean-stats.t.ppf(.975,n-1)*se,ES_excess_t_hi=mean+stats.t.ppf(.975,n-1)*se))
    pd.DataFrame(summaries).to_csv(HERE/'ablation_summary.csv',index=False)
    contrast_rows=[]
    for (accounting,scale),group in df.groupby(['accounting','hourly_scale']):
        for metric in ('spearman','overlap','ES_excess_relative_pct'):
            wide=group.pivot(index='rep',columns=['margin','copula'],values=metric).dropna()
            required=[('student','t'),('empirical','t'),('student','empirical'),('empirical','empirical')]
            if not all(k in wide.columns for k in required):continue
            a,b,c,d=[wide[k] for k in required]
            for name,delta in [('empirical_minus_student_margins_t_copula',b-a),
                               ('empirical_minus_student_margins_empirical_copula',d-c),
                               ('empirical_minus_t_copula_student_margins',c-a),
                               ('empirical_minus_t_copula_empirical_margins',d-b),
                               ('two_factor_interaction',d-c-b+a)]:
                n=len(delta);se=delta.std(ddof=1)/np.sqrt(n);margin=stats.t.ppf(.975,n-1)*se
                contrast_rows.append(dict(accounting=accounting,hourly_scale=scale,metric=metric,contrast=name,
                    paired_replications=n,mean_difference=delta.mean(),mc_se=se,t_lo=delta.mean()-margin,t_hi=delta.mean()+margin))
    pd.DataFrame(contrast_rows).to_csv(HERE/'ablation_paired_contrasts.csv',index=False)
    diagnostics=[]
    for row in complete:
        diagnostics.append(pd.read_csv(HERE/f'ablation_diagnostics_rep{row["rep"]}_{row["margin"]}_{row["copula"]}.csv'))
    if diagnostics:
        detail=pd.concat(diagnostics,ignore_index=True);detail.to_csv(HERE/'ablation_diagnostics_all.csv',index=False)
        detail['abs_error']=np.abs(detail.generated-detail.reference)
        detail['signed_error']=detail.generated-detail.reference
        detail.groupby(['margin','copula','level','metric','q'],dropna=False).agg(mean_generated=('generated','mean'),mean_reference=('reference','mean'),mean_abs_error=('abs_error','mean'),mean_signed_error=('signed_error','mean')).reset_index().to_csv(HERE/'ablation_diagnostic_summary.csv',index=False)
    print('Complete cells:',len(complete),'of16',flush=True)
if __name__=='__main__':main()
