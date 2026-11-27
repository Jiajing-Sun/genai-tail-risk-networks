"""Build the one-page red FHS insert only after all160 panels and allocation checks."""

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
import pandas as pd
P=Path(__file__).resolve().parent
M=pd.read_csv(P/'network_metrics.csv');D=pd.read_csv(P/'diagnostics.csv')
A=pd.read_csv(P/'allocation_outcomes.csv');C=pd.read_csv(P/'allocation_precision.csv')
single=M[M.level=='single'];aggregate=M[M.level=='aggregate']
assert len(single)==160 and len(aggregate)==16 and len(D)==160
assert len(A)==4 and len(C)==4
names={'main':'Unscaled','riskmatched':'Risk-matched'}
main=A[(A.variant=='main')&(A.strategy=='FHS')].iloc[0]
risk=A[(A.variant=='riskmatched')&(A.strategy=='FHS')].iloc[0]
parts=[r'''% Generated from complete FHS tables by empirical_fhs/build_fragment.py.
{\color{red}
\subsection*{Post-review filtered historical simulation baseline}
We added joint filtered historical simulation (FHS) on all sixteen primary Binance
refits, with ten generated panels per refit. The original GJR-GARCH-t filter
specification is retained. Its fitted standardized residual vectors are sampled
jointly across assets and independently over generated hours, then passed through
the fitted volatility recursions from randomly selected historical conditional
states. No primary-generator configuration or allocation rule is retuned. Each
network uses the original historical effective row count and the same weekly-path
burn-in, scaling and penalty selection rule.

This is a classical filtered-resampling baseline that retains the observed joint
residual tails. It is not a Tail-GAN reproduction or a neural model trained on a
tail-risk objective. Empirical residual support limits extrapolation, and the
method assumes the fitted filter captures residual serial dependence. The
checkerboard rank representation used by the ablation reconstructs these sampled
residual vectors exactly; its within-rank jitter leaves FHS paths unchanged.
''']
parts.append(f'''\nAcross the sixteen refits, aggregate top-three overlap with the historical
network averages {aggregate.N_top3.mean():.3f}, score correlation {aggregate.N_spearman.mean():.3f},
and relative Frobenius error {aggregate.N_fro.mean():.3f}.
The single-panel network criterion is met in {int(single.pass_network.sum())}/160 panels,
and the aggregate criterion in {int(aggregate.pass_network.sum())}/16 refits.
Under the primary diagnostic sample construction and historical bootstrap bands,
{int(D.pass_six.sum())}/160 panels meet all six conventional diagnostics and
{int(D.pass_D_energy24.sum())}/160 meet the energy-distance band. These are
descriptive reference-band counts, not calibrated hypothesis tests.

The unchanged half-top-three allocation differs from the historical-network
allocation at {int(main.changed_refits_vs_HN)}/16 rebalances. Table~\\ref{{tab:revision-fhs-allocation}}
reports realized outcomes and paired two-quarter conditional intervals. Resampling
retains complete quarterly loss paths and uses identical indices for FHS and HN;
each interval uses 4,000 draws. The intervals condition on the fitted strategies
and do not include new fitting histories or generator-training uncertainty.
''')
parts.append(r'''
\begin{table}[htbp]\centering\color{red}\small
\caption{FHS allocation outcomes and conditional ES differences from HN}
\label{tab:revision-fhs-allocation}
\begin{tabular}{lrrrrr}\toprule
Convention & HN ES (\%) & FHS ES (\%) & FHS vol. (\%) & Difference (pp) & 95\% interval (pp) \\
\midrule
''')
for variant in ['main','riskmatched']:
    hn=A[(A.variant==variant)&(A.strategy=='HN')].iloc[0]
    fhs=A[(A.variant==variant)&(A.strategy=='FHS')].iloc[0]
    ci=C[(C.variant==variant)&(C.scheme=='quarter_circular_blocks')].iloc[0]
    parts.append(f'{names[variant]} & {hn.ES95_daily_pct:.3f} & {fhs.ES95_daily_pct:.3f} & {fhs.ann_vol_pct:.2f} & {fhs.ES_difference_vs_HN_pp:+.3f} & $[{ci.percentile_lo_pp:.3f},{ci.percentile_hi_pp:.3f}]$'+r' \\'+'\n')
parts.append('\\bottomrule\\end{tabular}\\end{table}\n')
c0=C[(C.variant=='main')&(C.scheme=='daily_stationary')].iloc[0]
c1=C[(C.variant=='riskmatched')&(C.scheme=='daily_stationary')].iloc[0]
parts.append(f'''\nThe paired 20-day stationary-bootstrap intervals are
$[{c0.percentile_lo_pp:.3f},{c0.percentile_hi_pp:.3f}]$ percentage points before risk matching
and $[{c1.percentile_lo_pp:.3f},{c1.percentile_hi_pp:.3f}]$ after it.
FHS average turnover is {main.avg_turnover:.3f} before and {risk.avg_turnover:.3f} after
risk matching. Its risk-matching scale ranges from {risk.scale_min:.3f} to {risk.scale_max:.3f};
maximum drifting gross risky exposure is {risk.max_drifting_risky_gross:.3f}. Cash and
borrowing carry zero interest. All comparisons use the existing historical-network
target and unchanged trailing 2,160-hour covariance convention.
}}\n''')
(P/'supplement_fhs_red.tex').write_text('\n'.join(parts))
summary=(f'Post-review FHS: aggregate top-three overlap {aggregate.N_top3.mean():.3f}; '
         f'network criterion {int(single.pass_network.sum())}/160 panels; '
         f'six diagnostics {int(D.pass_six.sum())}/160. '
         f'Risk-matched ES difference from HN {risk.ES_difference_vs_HN_pp:+.4f} pp; '
         'paired two-quarter interval '
         f'[{C[(C.variant=="riskmatched")&(C.scheme=="quarter_circular_blocks")].iloc[0].percentile_lo_pp:.4f}, '
         f'{C[(C.variant=="riskmatched")&(C.scheme=="quarter_circular_blocks")].iloc[0].percentile_hi_pp:.4f}] pp. '
         'FHS is a classical filtered-resampling baseline, not a tail-trained neural model.\n')
(P/'main_summary.txt').write_text(summary)
print(summary)
