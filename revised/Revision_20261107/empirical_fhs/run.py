"""Post-review joint filtered historical simulation on all16 primary refits.

Frozen GJR-GARCH filter as in original comparator; jointly resample empirical
standardized-residual vectors, preserving their empirical contemporaneous tails.
No tail neural objective or Tail-GAN reproduction is claimed. One fitted model,
ten panels and original effective network row count per refit. All source inputs
are read only. Resume from per-network checkpoints.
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
import sys,json,pickle,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'Revision_20261107'/'simulation_followup'))
import netlib as NL
import diagnostics as DG
import gens_classic as GC
from run_refit import window,paths_to_panel
from evaluate_networks import TEST_DATES,load_refit
from ablation import generate

def main():
    HERE.mkdir(exist_ok=True)
    spec=HERE/'design.json'
    if not spec.exists():spec.write_text(json.dumps({'date':'2026-11-07','dates':TEST_DATES,
        'R':10,'generator':'joint empirical-residual filtered historical simulation',
        'filter':'same fitted GJR-GARCH-t filter as original GARCH comparator',
        'innovations':'joint contemporaneous standardized residual rows, iid over generated hours',
        'starting_states':'fitted conditional state at randomly selected historical hours',
        'seed':'800000 + chronological refit index; separate predetermined residual stream',
        'status':'post-review exploratory baseline; no retuning of primary generators',
        'limitation':'inherits marginal GJR filter specification; empirical residual tails have finite historical support; not a tail-trained neural generator'},indent=2))
    extra=pickle.load(open(ROOT/'outputs'/'eval_extra_conf_all.pkl','rb'))
    metrics=[];stats=[];targets=[];account=[]
    for ix,d in enumerate(TEST_DATES):
        od=HERE/d;od.mkdir(exist_ok=True);t=time.time()
        ref,_=load_refit('conf',d);x,seg,scale,cols,_=window('conf',d)
        ff=od/'fitted_filter.pkl'
        if ff.exists():fit=pickle.load(open(ff,'rb'))
        else:
            fit=GC.GarchTCopula().fit(x,seg);ff.write_bytes(pickle.dumps(fit))
        K=ref['K'];R=10;n_eff=ref['n_eff']
        pf=od/'paths.npz'
        if pf.exists():
            with np.load(pf) as z:P=z['P']
        else:
            P,_=generate(fit,R*K,ix,margin='empirical',copula='empirical')
            np.savez_compressed(pf,P=P)
        nets=[];bs=extra[d]['bands'];wo=ref['obs']['W']
        for p in range(R):
            nf=od/f'network_{p}.npz'
            if nf.exists():
                with np.load(nf) as z:n={k:z[k] for k in z.files}
            else:
                xx,ss=paths_to_panel(P[p*K:(p+1)*K]);n=NL.estimate_network(xx,ss,n_max=n_eff)
                assert n['n_obs']==n_eff
                np.savez_compressed(nf,**n)
                print(d,'panel',p,'completed',flush=True)
            nets.append(n['W'])
            m=DG.net_discrepancy(n['W'],wo)
            m.update(date=d,panel=p,level='single',pass_network=
                m['N_fro']<=bs['pairs'].N_fro.quantile(.95) and m['N_spearman']>=bs['pairs'].N_spearman.quantile(.05))
            metrics.append(m)
            st=DG.panel_stats(P[p*K:(p+1)*K],scale,DG.benchmark_portfolios(len(cols)))
            dd=DG.stat_discrepancy(st,ref['stats_obs'])
            for k in ('D_quantile','D_acf','D_acf2','D_corr','D_VaR','D_ES','D_energy24'):
                dd['pass_'+k]=dd[k]<=bs['stats_pairs'][k].quantile(.95)
            dd['pass_six']=all(dd['pass_'+k] for k in ('D_quantile','D_acf','D_acf2','D_corr','D_VaR','D_ES'))
            stats.append(dict(date=d,panel=p,**dd))
            account.append(dict(date=d,panel=p,paths=K,segments=K,raw_rows=K*168,
                burn_rows=K*24,n_used=n_eff,eligible_trim=K*144-n_eff))
        w=np.mean(nets,axis=0);m=DG.net_discrepancy(w,wo)
        m.update(date=d,panel=-1,level='aggregate',pass_network=
            m['N_fro']<=bs['agg'].N_fro.quantile(.95) and m['N_spearman']>=bs['agg'].N_spearman.quantile(.05))
        metrics.append(m)
        rank=NL.rank_nodes(w)
        for j,c in enumerate(cols):targets.append(dict(date=d,asset=c,rank=rank.index(j)+1,
            target_weight=.05 if j in rank[:3] else .85/7))
        pd.DataFrame(metrics).to_csv(HERE/'network_metrics.csv',index=False)
        pd.DataFrame(stats).to_csv(HERE/'diagnostics.csv',index=False)
        pd.DataFrame(targets).to_csv(HERE/'targets.csv',index=False)
        pd.DataFrame(account).to_csv(HERE/'row_accounting.csv',index=False)
        print(d,'all panels seconds',time.time()-t,flush=True)
    m=pd.DataFrame(metrics);s=pd.DataFrame(stats)
    summary={'network_means':m.groupby('level')[['N_fro','N_spearman','N_top3','pass_network']].mean().to_dict(),
       'six_pass_count':int(s.pass_six.sum()),'energy_pass_count':int(s.pass_D_energy24.sum()),
       'network_single_pass_count':int(m[m.level=='single'].pass_network.sum()),'panels':len(s)}
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
