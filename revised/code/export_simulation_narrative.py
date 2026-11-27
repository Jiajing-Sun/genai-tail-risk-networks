"""Summarise revised simulation values from saved evaluation outputs."""
import json
import pandas as pd
from common import ROOT,TAB

def main():
    summary=pd.read_csv(TAB/'sim_summary.csv')
    keep=['HN (observed)','SB aggregated','GARCH aggregated','DDPM aggregated']
    stable=summary[summary.stable&summary.source.isin(keep)].copy()
    columns=['design','n','source','reps','estimable_reps','structurally_unestimable_reps',
             'spearman','top3','top3_all3','ES_excess_pct','ES_vs_EW_pct']
    stable[columns].to_csv(TAB/'simulation_narrative_key_numbers.csv',index=False)
    long=pd.read_csv(TAB/'sim_long.csv')
    shared=long[(long.n==17520)&(long.rep<4)&long.stable&long.source.isin(keep)]
    common=(shared.groupby(['design','source']).agg(replications=('rep','nunique'),
        recoveries=('N_top3',lambda x:int((x==3).sum())),mean_overlap=('N_top3','mean'),
        spearman=('N_spearman','mean'),ES_excess_pct=('ES_excess_vs_oracle_pct','mean')).reset_index())
    common.to_csv(TAB/'simulation_common_four.csv',index=False)
    changed=summary[summary.source.isin(keep)&summary.eval_regime.isin(['R2','T2'])]
    range_=[float(changed.ES_excess_pct.min()),float(changed.ES_excess_pct.max())]
    report=dict(stable_cells=stable[columns].to_dict(orient='records'),
                common_four=common.to_dict(orient='records'),regime_change_ES_excess_range_pct=range_)
    (TAB/'simulation_narrative_key_numbers.json').write_text(json.dumps(report,indent=2))
    with (ROOT/'REVISION_FINDINGS.txt').open('a') as out:
        out.write('\nFINAL SIMULATION NARRATIVE NUMBERS\n')
        out.write(stable[columns].to_string(index=False)+'\n')
        out.write('Common four replications (n17520, stable regimes):\n'+common.to_string(index=False)+'\n')
        out.write(f'Regime-change mean relative ES-excess range: {range_[0]:.9f}--{range_[1]:.9f} percent.\n')
        out.write('All 200 replications processed; B8760 rep30 is structurally unestimable at L=1. Recovery counts it as failure; SB network/ES means in this cell use49, as explicit in the summary denominators.\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
