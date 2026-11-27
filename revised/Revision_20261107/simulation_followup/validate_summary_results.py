"""Independent saved-table checks of structural failures and MC denominators."""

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
import hashlib,json
import numpy as np
import pandas as pd
from scipy import stats
from simulation_gate import validate_summary

HERE=Path(__file__).resolve().parent

def main():
    meta=validate_summary()
    fit=pd.read_csv(HERE/'simulation_fit_status.csv')
    outcomes=pd.read_csv(HERE/'replication_outcomes.csv')
    summary=pd.read_csv(HERE/'monte_carlo_summary.csv')
    assert len(fit)==200 and not fit.duplicated(['design','n','rep']).any()
    assert fit.networks.sum()==995 and fit.version.eq('boundary_corrected').all()
    bad=outcomes[outcomes.estimation_status=='structurally_unestimable']
    assert len(bad)==15 and set(zip(bad.design,bad.n,bad.rep,bad.model))=={('B',8760,30,'SB')}
    assert bad.recovery.eq(0).all() and bad.top3.isna().all()
    for col in ['overlap','spearman','strategy_ES','ES_difference','ES_excess_relative_pct','ES_vs_EW_relative_pct']:
        assert bad[col].isna().all(),('Fabricated failure statistic',col)
    assert np.isfinite(bad.oracle_ES).all()
    keys=['design','n','eval_regime','stable','model','version','accounting','hourly_scale']
    checked=0
    for _,row in summary.iterrows():
        g=outcomes
        for key in keys:g=g[g[key]==row[key]]
        if row.scope=='common_four':g=g[(g.n==17520)&(g.rep<4)]
        assert len(g)==row.replications==row.recovery_denominator
        finite=g.ES_difference.notna().sum()
        assert finite==row.network_and_ES_denominator
        assert len(g)-finite==row.failed_replications
        k=int(g.recovery.sum());ci=stats.binomtest(k,len(g)).proportion_ci(method='exact')
        np.testing.assert_allclose([row.recovery_count,row.recovery_rate,row.recovery_exact_lo,row.recovery_exact_hi],
                                   [k,k/len(g),ci.low,ci.high],rtol=1e-12,atol=1e-12)
        for col in ['ES_difference','ES_excess_relative_pct','ES_vs_EW_relative_pct']:
            vals=g[col].dropna().to_numpy();n=len(vals)
            se=np.std(vals,ddof=1)/np.sqrt(n)
            margin=stats.t.ppf(.975,n-1)*se
            np.testing.assert_allclose([row[col+'_mean'],row[col+'_mc_se'],row[col+'_t_lo'],row[col+'_t_hi']],
                                       [vals.mean(),se,vals.mean()-margin,vals.mean()+margin],rtol=1e-12,atol=1e-12)
        checked+=1
    affected=summary[(summary.design=='B')&(summary.n==8760)&(summary.model=='SB')]
    assert len(affected)==15 and affected.recovery_denominator.eq(50).all()
    assert affected.network_and_ES_denominator.eq(49).all()
    assert affected.failed_replications.eq(1).all()
    files=['simulation_fit_status.csv','simulation_structural_failures.csv','replication_outcomes.csv','monte_carlo_summary.csv']
    report=dict(status='passed',processed_SB_replicates=200,estimable_SB_replicates=199,failed_SB_replicates=1,
                estimated_SB_networks=995,summary_rows_independently_recalculated=checked,
                failure_outcome_rows=len(bad),failure_has_no_fabricated_network_or_portfolio=True,
                affected_recovery_denominator=50,affected_network_and_ES_denominator=49,
                sources={f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files})
    (HERE/'summary_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
