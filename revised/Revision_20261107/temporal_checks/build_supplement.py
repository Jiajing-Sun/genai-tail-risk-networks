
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
HERE=Path(__file__).resolve().parent
d=pd.read_csv(HERE/'matched_quarters.csv');a=pd.read_csv(HERE/'long_lag_dependence.csv')
b=pd.read_csv(HERE/'block_sensitivity.csv');r=pd.read_csv(HERE/'regime_es.csv')
assert len(d)==16 and len(b)==12,'Wait for all matched and block-length checks'
t=r'''\begingroup\color{red}
\section{Post-review temporal scale and ex ante states}\label{sup:temporal-checks}
The original fitting-window/following-quarter comparison mixes different estimation lengths. We therefore compare the previous and following three calendar months at every test date, using the same preceding 24-month asset scales and the smaller of their eligible-row counts. Both sides retain the first that-many eligible rows, without crossing missing-data segments. The following quarter is strictly an ex post diagnostic and never supplies a portfolio decision. This removes unequal effective sample length but does not remove sampling variation or establish a change in population dependence.

'''
t+=f"Across 16 paired comparisons, effective counts range from {d.n_used.min():,} to {d.n_used.max():,}. Mean relative Frobenius discrepancy is {d.N_fro.mean():.3f}, score correlation {d.N_spearman.mean():.3f} and top-three overlap {d.N_top3.mean():.4f}; sets agree exactly at {int((d.N_top3==3).sum())} of 16 dates. The archive reports every date and both untrimmed eligible counts.\n\n"
t+=r'''To examine persistence outside a generated week, we compute observed equal-weighted \emph{scaled}-market return and squared-return autocorrelations at 24, 72, 168, 336 and 672 hours in the original fitting histories. Lagged pairs must belong to the same complete-data segment. Choi (2026) motivates separating heavy-tailed marginal features from temporal dependence; these simple correlations are not a multifractal decomposition or a replication of that paper.

\begin{center}\small
\textbf{Table T1.} Long-lag observed dependence (median across 16 refits)\\[5pt]
\begin{tabular}{rrrrr}\toprule
Lag (hours) & Return ACF & Range & Squared-return ACF & Range\\\midrule
'''
for lag in [24,72,168,336,672]:
    x=a[(a.lag_hours==lag)&(~a.squared)].acf;y=a[(a.lag_hours==lag)&a.squared].acf
    t+=f"{lag} & {x.median():.4f} & [{x.min():.4f}, {x.max():.4f}] & {y.median():.4f} & [{y.min():.4f}, {y.max():.4f}]"+r' \\'+'\n'
t+=r'''\bottomrule\end{tabular}\end{center}
These overlapping-window statistics are descriptive, not independent tests. A weekly generator cannot identify persistence beyond its 168-hour path length merely because a within-week ACF check is favourable.

For a matched-length reference sensitivity, we resample from the preceding 24-month history at the four preselected January dates. Each block length (84, 168 or 336 hours) uses 100 independent draws, with the 24-hour history discarded at every block boundary and replenishment to that date's matched-quarter effective count. The 4,950 pair recombinations reuse those 100 draws. These are references for quarter-length networks; they do not replace the primary full-window bands. All rely on a stationary-history resampling approximation rather than establish stationarity of the market process.

\begin{center}\small
\textbf{Table T2.} Block-length reference sensitivity, averaged over four January dates\\[5pt]
\begin{tabular}{rrrrr}\toprule
Block hours & \shortstack{Frobenius\\95th percentile} & \shortstack{Score correlation\\5th percentile} & Mean overlap & \shortstack{Original\\draws/date}\\\midrule
'''
for H,z in b.groupby('block_hours'):
    t+=f"{H} & {z.fro_q95.mean():.3f} & {z.spearman_q05.mean():.3f} & {z.mean_top3.mean():.3f} & 100"+r' \\'+'\n'
t+=r'''\bottomrule\end{tabular}\end{center}
The per-date cutoffs and achieved effective counts are supplied in the archive; averages alone should not be interpreted as one universal threshold.

Finally, the post-review state label uses the preceding 90-day raw equal-weighted market volatility, compared with the median of monthly 90-day volatilities available from April 2020 through December 2021. It uses no following-quarter outcome. The pre-test threshold is 99.48\% annualised. Only the July 2022 rebalance is above it; its following quarter contains 92 days and only five empirical ES-tail observations. The other 15 quarters contain 1,369 days. We retain this sparse classification instead of choosing another cutoff to fill the high-state cell.

\begin{center}\small
\textbf{Table T3.} Descriptive risk-matched ES under the lagged-state label (\%)\\[5pt]
\begin{tabular}{lrrrr}\toprule
State & HN & SB & GARCH-t & DDPM\\\midrule
'''
for state,label in [('above_pretest_median','Above pre-test median (1 quarter)'),('below_pretest_median','Below pre-test median (15 quarters)')]:
    z=r[r.state==state].set_index('strategy')
    t+=label+' & '+' & '.join(f"{z.loc[n,'es95_pct']:.3f}" for n in ['HN','SN-SB','SN-GARCH','SN-DDPM'])+r' \\'+'\n'
t+=r'''\bottomrule\end{tabular}\end{center}
No uncertainty or state-interaction claim is based on the single above-threshold quarter. This exploratory definition does not change the original prespecified 121.3\% contemporaneous-volatility state, for which there are still no high-state test quarters. Cumulative event returns, within-state ES and an ex ante state label are distinct summaries.
\endgroup
'''
(HERE/'supplement.tex').write_text(t)
print(HERE/'supplement.tex')
