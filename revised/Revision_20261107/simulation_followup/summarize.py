"""Simulation Monte Carlo uncertainty, matched replications and daily wealth accounting.
Original simulation fits are read-only. Corrected SB fits are preferred when present.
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
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
import netlib as NL
import backtest as BT

POST={'A':['R0','R1m','R1s','R2'],'B':['T0','T1s','T2']}
SOURCES=set()
def read(path):
    SOURCES.add(path)
    return pickle.loads(path.read_bytes())
def es(x):
    q=np.quantile(x,.95)
    return float(x[x>=q].mean())
def main():
    refs={rg:read(ROOT/'outputs/simulation'/f'reference_{rg}.pkl') for rgs in POST.values() for rg in rgs}
    cache={}
    def loss_es(rg,top,accounting,scale):
        key=(rg,tuple(sorted(top)),accounting,scale)
        if key not in cache:
            daily=refs[rg]['daily'].astype(np.float64)
            w=BT.target_weights(top,10) if len(top) else np.repeat(.1,10)
            loss=-(daily@w)*scale if accounting=='additive' else -logsumexp(daily*scale+np.log(w),axis=1)
            cache[key]=es(loss)
        return cache[key]
    records={}
    corrected_count=0
    sb_fit_status=[]
    for design in ('A','B'):
        files=[ROOT/'outputs/simulation'/f'sim_{design}_classic_n{n}_reps0-49.pkl' for n in (8760,17520)]
        files+=[ROOT/'outputs/simulation'/f'sim_{design}_ddpm_n17520_reps0-3.pkl']
        for filename in files:
            results=read(filename)
            corrected_file=_archive_outputs()/'simulation'/filename.name
            corrected={}
            if corrected_file.exists():
                corrected={r['rep']:r for r in read(corrected_file)}
            for r in results:
                models={'HN':[r['obs']]}
                versions={'HN':'archived'}
                statuses={'HN':'estimated'}
                reasons={'HN':''}
                for name,out in r['gens'].items():
                    if name not in ('SB','GARCH','DDPM'):continue
                    if name=='SB':
                        cr=corrected.get(r['rep'])
                        checkpoint=_archive_outputs()/'simulation'/'boundary_checkpoints'/f'{filename.stem}_rep{r["rep"]}.pkl'
                        if (cr is None or cr['gens']['SB'].get('boundary_version')!=1) and checkpoint.exists():cr=read(checkpoint)
                        if cr and cr['gens']['SB'].get('boundary_version')==1:
                            out=cr['gens']['SB'];versions[name]='boundary_corrected';corrected_count+=1
                        else:versions[name]='archived_boundary_not_corrected'
                    else:versions[name]='archived'
                    statuses[name]=out.get('estimation_status','estimated')
                    reasons[name]=out.get('reason','')
                    if statuses[name]=='structurally_unestimable':
                        assert name=='SB' and not out['nets']
                        assert (design,r['n'],r['rep'])==('B',8760,30) and out['mean_block_length']==1
                    else:
                        assert len(out['nets'])>0
                    models[name]=out['nets']
                    if name=='SB':
                        sb_fit_status.append(dict(design=design,n=r['n'],rep=r['rep'],version=versions[name],
                            estimation_status=statuses[name],failure_reason=reasons[name],networks=len(out['nets']),
                            mean_block_length=out.get('mean_block_length',np.nan),
                            replenishment_scheme=out.get('replenishment_scheme','legacy_metadata_pending')))
                for name,ws in models.items():
                    key=(design,r['n'],r['rep'],name)
                    records[key]=dict(design=design,n=r['n'],rep=r['rep'],model=name,
                        W=np.mean(ws,axis=0) if len(ws) else None,version=versions[name],
                        estimation_status=statuses[name],failure_reason=reasons[name])
    fit_status=pd.DataFrame(sb_fit_status)
    fit_status.to_csv(HERE/'simulation_fit_status.csv',index=False)
    failures=fit_status[fit_status.estimation_status=='structurally_unestimable']
    failures.to_csv(HERE/'simulation_structural_failures.csv',index=False)
    rows=[]
    for r in records.values():
        valid=r['W'] is not None
        top=NL.rank_nodes(r['W'])[:3] if valid else []
        for rg in POST[r['design']]:
            oracle=NL.rank_nodes(refs[rg]['W'])[:3]
            overlap=len(set(top)&set(oracle)) if valid else np.nan
            correlation=float(stats.spearmanr(NL.node_scores(r['W'])[0],NL.node_scores(refs[rg]['W'])[0]).statistic) if valid else np.nan
            for accounting,scale in [('additive',1.),('compounded_log_wealth',.0025),('compounded_log_wealth',.005),('compounded_log_wealth',.01),('compounded_log_wealth',.02)]:
                strategy=loss_es(rg,top,accounting,scale) if valid else np.nan
                benchmark=loss_es(rg,oracle,accounting,scale)
                equal=loss_es(rg,[],accounting,scale)
                rows.append({k:v for k,v in r.items() if k!='W'}|dict(eval_regime=rg,stable=rg==POST[r['design']][0],
                    top3=' '.join(map(str,sorted(top))),reference_top3=' '.join(map(str,sorted(oracle))),overlap=overlap,
                    recovery=int(overlap==3),spearman=correlation,accounting=accounting,hourly_scale=scale,
                    strategy_ES=strategy,oracle_ES=benchmark,ES_difference=strategy-benchmark,
                    ES_excess_relative_pct=100*(strategy/benchmark-1),ES_vs_EW_relative_pct=100*(strategy/equal-1)))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/'replication_outcomes.csv',index=False)
    summaries=[]
    keys=['design','n','eval_regime','stable','model','version','accounting','hourly_scale']
    for scope,subset in [('all_available',df),('common_four',df.query('n==17520 and rep<4'))]:
        for key,g in subset.groupby(keys):
            n=len(g);k=int(g.recovery.sum())
            finite=int(g.ES_difference.notna().sum())
            ci=stats.binomtest(k,n).proportion_ci(.95,method='exact')
            row=dict(zip(keys,key))|dict(scope=scope,replications=n,recovery_count=k,recovery_rate=k/n,
                recovery_denominator=n,network_and_ES_denominator=finite,failed_replications=n-finite,
                recovery_exact_lo=ci.low,recovery_exact_hi=ci.high,mean_overlap=g.overlap.mean(),mean_spearman=g.spearman.mean())
            for col in ['ES_difference','ES_excess_relative_pct','ES_vs_EW_relative_pct']:
                values=g[col].dropna();nf=len(values)
                mean=values.mean();se=values.std(ddof=1)/np.sqrt(nf) if nf else np.nan
                margin=stats.t.ppf(.975,nf-1)*se if nf>1 else np.nan
                row.update({col+'_mean':mean,col+'_mc_se':se,col+'_t_lo':mean-margin,col+'_t_hi':mean+margin})
            summaries.append(row)
    pd.DataFrame(summaries).to_csv(HERE/'monte_carlo_summary.csv',index=False)
    # Paired DDPM minus conventional differences on identical four training realizations.
    matched=[]
    gkeys=['design','eval_regime','accounting','hourly_scale']
    for key,g in df.query('n==17520 and rep<4').groupby(gkeys):
        for comparator in ('HN','SB','GARCH'):
            pivot=g[g.model.isin(['DDPM',comparator])].pivot(index='rep',columns='model',values='ES_excess_relative_pct')
            if set(pivot.columns)!={'DDPM',comparator}:continue
            delta=(pivot.DDPM-pivot[comparator]).dropna()
            se=delta.std(ddof=1)/np.sqrt(len(delta));margin=stats.t.ppf(.975,len(delta)-1)*se
            matched.append(dict(zip(gkeys,key))|dict(comparator=comparator,paired_replications=len(delta),
                DDPM_minus_comparator_relative_ES_pp=delta.mean(),mc_se=se,t_lo=delta.mean()-margin,t_hi=delta.mean()+margin))
    pd.DataFrame(matched).to_csv(HERE/'matched_four_paired.csv',index=False)
    refrows=[];reference_allocations=[]
    for rg,original in refs.items():
        versions=[('original_seed10000',original)]
        versions += [(p.stem,read(p)) for p in sorted(HERE.glob(f'reference_{rg}_seed*_n500000.pkl'))]
        original_top=NL.rank_nodes(original['W'])[:3]
        original_w=BT.target_weights(original_top,10)
        for label,ref in versions:
            top=NL.rank_nodes(ref['W'])[:3];w=BT.target_weights(top,10);daily=ref['daily'].astype(float)
            for accounting,scale in [('additive',1.),('compounded_log_wealth',.0025),('compounded_log_wealth',.005),('compounded_log_wealth',.01),('compounded_log_wealth',.02)]:
                if accounting=='additive':
                    own=es(-(daily@w));anchor=es(-(daily@original_w))
                else:
                    own=es(-logsumexp(daily*scale+np.log(w),axis=1))
                    anchor=es(-logsumexp(daily*scale+np.log(original_w),axis=1))
                refrows.append(dict(regime=rg,reference=label,accounting=accounting,hourly_scale=scale,n_daily=len(daily),
                    top3=' '.join(map(str,sorted(top))),top3_overlap_original=len(set(top)&set(original_top)),
                    score_spearman_original=stats.spearmanr(NL.node_scores(ref['W'])[0],NL.node_scores(original['W'])[0]).statistic,
                    own_reference_ES=own,original_reference_allocation_ES=anchor))
                design='A' if rg.startswith('R') else 'B'
                choices={}
                for r in records.values():
                    if r['design']==design and r['n']==17520 and r['W'] is not None:
                        choices.setdefault((r['model'],r['version']),[]).append(tuple(sorted(NL.rank_nodes(r['W'])[:3])))
                costcache={}
                for (model,version),tops in choices.items():
                    vals=[]
                    for selected in tops:
                        if selected not in costcache:
                            selected_w=BT.target_weights(selected,10)
                            loss=-(daily@selected_w) if accounting=='additive' else -logsumexp(daily*scale+np.log(selected_w),axis=1)
                            costcache[selected]=100*(es(loss)/own-1)
                        vals.append(costcache[selected])
                    reference_allocations.append(dict(regime=rg,reference=label,accounting=accounting,hourly_scale=scale,
                        model=model,version=version,training_replications=len(vals),mean_ES_excess_relative_pct=np.mean(vals)))
    pd.DataFrame(refrows).to_csv(HERE/'reference_uncertainty.csv',index=False)
    pd.DataFrame(reference_allocations).to_csv(HERE/'reference_allocation_sensitivity.csv',index=False)
    corrected=fit_status[fit_status.version=='boundary_corrected']
    metadata=dict(corrected_SB_replicates=corrected_count,total_SB_replicates=200,code='summarize.py',
        corrected_SB_replicates_definition='Processed corrected records, including explicitly recorded structural failures; not the count of estimable networks.',
        processed_SB_replicates=len(corrected),
        estimable_SB_replicates=int(corrected.estimation_status.eq('estimated').sum()),
        failed_SB_replicates=int(corrected.estimation_status.eq('structurally_unestimable').sum()),
        estimated_SB_networks=int(corrected.networks.sum()),
        failure_records=failures.to_dict(orient='records'),
        failure_handling='Recovery uses the planned 50-replication denominator with structural failure counted as nonrecovery. Network-score and ES summaries use finite estimable replications only (49 in Design B, n=8760); no substitute network or portfolio is assigned.',
        reference_scope='MC intervals condition on one original500k reference; separate repeated-reference table reports variability',
        accounting='1day horizon: log returns r_h=scale*x_h; wealth V1/V0=sum_i w_i exp(sum_24h r_i); daily rebalance to the same selected target; no costs, no cash because weights sum1',
        primary_hourly_scale=.01,scale_sensitivity=[.0025,.005,.02],
        uncertainty='exact binomial recovery intervals; training-replication standard errors and t intervals for paired excess ES; n4 intervals descriptive and unstable',
        sources=[dict(path=str(_archive_relative(p)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(SOURCES)])
    (HERE/'summary_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('summary complete; processedSB',len(corrected),'estimable',metadata['estimable_SB_replicates'],
          'failed',metadata['failed_SB_replicates'],'of200 planned',flush=True)
if __name__=='__main__':main()
