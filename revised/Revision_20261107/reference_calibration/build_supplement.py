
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
d=pd.read_csv(HERE/'summary.csv');c=pd.read_csv(HERE/'cutoff_stability.csv')
assert len(d)==16 and d.histories.eq(30).all()
text=r'''\begingroup\color{red}
\section{Post-review reference construction and finite-sample calibration}\label{sup:reference-calibration}
Paired-bootstrap discrepancies perturb both network estimates; fixed-history discrepancies hold the observed estimate fixed. A generated network also shares its training history with that observed estimate. These targets are not interchangeable. In the empirical primary sample, the mean refit-specific 95th-percentile single-network Frobenius cutoff is 0.315 for pairs and 0.238 for a bootstrap estimate versus the observed network. Requiring both Frobenius and score-correlation bands, 152 of 160 corrected SB panels lie within the fixed-history bands, compared with 160 under paired bands. Neither construction supplies a calibrated probability of preserving a population rank.

The controlled experiment uses a five-asset stationary Gaussian vector AR(1), with coefficient 0.35, unit population variances and one-factor innovation correlation matrices. The factor-loading vectors are $(0.85,0.72,0.58,0.35,0.20)$ and $(0.70,0.65,0.500,0.495,0.20)$, labelled separated and near-tie. Each has 30 independent 2,040-hour histories, giving 2,016 eligible rows after the 24-hour history requirement. Scaling is estimated separately from each observed history and applied to all its targets. The estimator, quantile, covariates and GACV grid are the same as the manuscript's main estimator.

Each history supplies 100 independent moving-block bootstrap draws and ten further conditional bootstrap targets. Ten other targets use independent draws from the true process, assembled as 14 independent 168-hour paths with 200-hour burn-in and trimmed to the same 2,016 eligible rows. They are independent segmented histories, not one uninterrupted 2,040-hour trajectory. Single-panel targets and averages of ten targets are compared with the observed network. Paired single bands use all distinct pairs; aggregated bands draw 500 combinations of ten networks plus a separate comparator. Fixed-history aggregate bands compare the same averages with the observed network. These combinations reuse 100 original draws and do not increase the number of histories or independent bootstrap panels.

\begin{center}\small
\textbf{Table C1.} Joint within-band frequencies in the known-process experiment\\[5pt]
\begin{tabular}{lllrrr}
\toprule
Process & Target source & Level & Paired (MCSE) & Fixed (MCSE) & Top-three overlap\\
\midrule
'''
for process in ['separated','near_tie']:
    for source in ['conditional','independent']:
        for level in ['single','aggregate']:
            g=d[(d.process==process)&(d.source==source)&(d.level==level)].set_index('band')
            p,f=g.loc['paired'],g.loc['fixed']
            text+=f"{process.replace('_',' ')} & {source} & {level} & {p.within_joint_rate:.3f} ({p.mcse:.3f}) & {f.within_joint_rate:.3f} ({f.mcse:.3f}) & {p.mean_top3:.3f} \\\\\n"
text+=r'''\bottomrule\end{tabular}\end{center}
MCSE uses the 30 independent histories; the ten targets within a history are not treated as independent Monte Carlo replications. Top-three overlap compares the target with the observed history, not an error-free population set. For aggregate results, exact zero or one sample frequencies do not mean zero population uncertainty: Wilson 95\% intervals for 0/30 and 30/30 are $[0,0.114]$ and $[0.886,1]$. All aggregate Wilson intervals and per-history outcomes are in the archive.

In particular, no independent-process aggregate lies in the fixed-history joint band. Averaging removes much of the generated-panel noise but does not remove sampling error from the observed history. By contrast, conditional resampling and its fixed-history reference both inherit that history. This experiment demonstrates the consequences of changing the conditioning and centering; it does not establish that any displayed rate should be 95\%, validate the cryptocurrency bands, or supply formal rank coverage. Gaussian five-asset results need not transfer to heavy-tailed ten-asset histories. The near-tie process has lower independent-history top-three overlap than the separated process, despite often favourable coefficient bands.

\begin{center}\small
\textbf{Table C2.} Mean cutoffs under nested draw counts\\[5pt]
\begin{tabular}{rrrrrrr}
\toprule
$B$ & Sep. pair $F$ & Near pair $F$ & Sep. pair $\rho$ & Near pair $\rho$ & Sep. fixed-agg. $F$ & Near fixed-agg. $F$\\
\midrule
'''
m=c.groupby(['process','B','band'])[['fro_q95','spearman_q05']].mean()
for b in [20,30,50,100]:
    vals=[m.loc[(p,b,'paired_single'),k] for k in ['fro_q95','spearman_q05'] for p in ['separated','near_tie']]
    vals += [m.loc[(p,b,'fixed_aggregate'),'fro_q95'] for p in ['separated','near_tie']]
    text+=str(b)+' & '+' & '.join(f'{x:.3f}' for x in vals)+r' \\'+'\n'
text+=r'''\bottomrule\end{tabular}\end{center}
$F$ is the 95th-percentile relative Frobenius cutoff; $\rho$ is the 5th-percentile score-correlation cutoff. Each $B$ uses the first $B$ of the same 100 independently generated bootstrap panels, so columns of draw-count sensitivities are nested, not independent repetitions. Near-tie rank cutoffs are discrete and need not converge monotonically. The archive includes each history's cutoffs at 20, 30, 50 and 100 draws, rather than presenting the 500 recombinations as extra precision. These sensitivities reinforce the descriptive interpretation of the original 20- and 30-draw robustness exercises; they do not upgrade those exercises into calibrated tests.
\endgroup
'''
(HERE/'supplement.tex').write_text(text)
print(HERE/'supplement.tex')
