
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
import json,sys,pickle
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code'))
import diagnostics as DG
from evaluate_networks import TEST_DATES,load_refit
s=json.loads((HERE/'summary.json').read_text())
g=pd.read_csv(HERE/'third_fourth_gaps.csv')
rows=[]
for date in TEST_DATES:
    ref,res=load_refit('conf',date);wo=ref['obs']['W'];ov={}
    for gen in ['SB','GARCH','DDPM']:
        rr=res[(gen,1)] if (gen,1) in res else None
        if rr is None:
            p=(_archive_refits()/'conf'/date/f'results_{gen}_s1.pkl') if gen=='SB' else _archive_refits()/'conf'/date/f'results_{gen}_s1.pkl'
            rr=pickle.load(open(p,'rb'))
        if gen=='SB':rr=pickle.load(open(_archive_refits()/'conf'/date/'results_SB_s1.pkl','rb'))
        # The archived result format uses the same network list as the evaluation.
        nets=rr['nets']
        ov[gen]=DG.net_discrepancy(np.mean([n['W'] for n in nets],axis=0),wo)['N_top3']
    rows.append(dict(date=date,**ov,SB_minus_GARCH=ov['SB']-ov['GARCH'],SB_minus_DDPM=ov['SB']-ov['DDPM'],GARCH_minus_DDPM=ov['GARCH']-ov['DDPM']))
pd.DataFrame(rows).to_csv(HERE/'paired_primary_overlaps.csv',index=False)
text=r'''\begingroup\color{red}
\section{Post-review ranks, quantile specificity and reversal control}\label{sup:network-checks}
The primary endpoint is aggregated top-three overlap; the single-panel classification instead combines Frobenius discrepancy and score correlation. On the 16 dates, mean overlaps are 2.6875, 2.1875 and 1.8750 for SB, GARCH-t and DDPM. Paired differences are therefore 0.5000 (SB minus GARCH-t), 0.8125 (SB minus DDPM) and 0.3125 (GARCH-t minus DDPM). The archive reports each paired date in \path|paired_primary_overlaps.csv|. We deliberately do not attach an independent-refit standard error: adjacent 24-month histories overlap by about 21 months, and there are only 16 decisions.

The primary diagnostic breakdown is recorded in \path|diagnostic_summary.csv|. In the order marginal quantiles, return ACF, squared-return ACF, contemporaneous correlation, VaR and ES, acceptance counts among 160 panels are $(159,160,160,160,158,159)$ for SB, $(87,0,7,41,157,135)$ for GARCH-t and $(108,160,1,0,154,156)$ for DDPM. Thus GARCH-t's six-diagnostic conjunction is limited particularly by serial-dependence summaries, and DDPM's by squared-return dependence and correlation; their frequent marginal VaR/ES acceptance does not imply joint conventional acceptance. The separately calculated energy counts are 156, 99 and 104, respectively.

For the first 50 moving-block-bootstrap panels at each date, six-diagnostic acceptance is 774/800 (96.75\%) and joint two-metric network acceptance is 796/800 (99.5\%). These panels are compared with the fixed observed history using bands derived from pairs in the same original 100-draw pool. These are conditional descriptive reference acceptance rates, not independent validation of nominal joint coverage. They should not be confused with the separately reported equal-week sensitivity or the independent-history calibration experiment below.

For each observed history, we fix the identities of its third- and fourth-ranked nodes and compute their score difference in each of the original 100 block-bootstrap networks. All 16 central 95\% bootstrap intervals include zero. These are descriptive intervals for the fixed observed pair, not intervals for the ordered third-minus-fourth gap and not calibrated population-rank confidence sets. The bootstrap can change the ordering of the two fixed assets; sorting the gap within every draw would suppress exactly that uncertainty. \path|third_fourth_gaps.csv| lists the asset identities, observed gap, interval and sign-crossing frequency; \path|asset_inclusion.csv| lists all 160 asset/date inclusion frequencies. Hall and Miller (2009) explain why empirical ranks near ties require particular care and why ordinary bootstrap ranks need not supply valid inferential coverage.

\begin{center}\small
\textbf{Table N1.} Alternative quantile networks relative to the observed 5\% network\\[5pt]
\begin{tabular}{rrrrr}\toprule
Quantile & Top-three overlap & Score correlation & Relative Frobenius & Always-positive agreement\\\midrule
'''
for r in s['quantile_means']:
    text+=f"{r['tau']:.2f} & {r['N_top3']:.4f} & {r['N_spearman']:.3f} & {r['N_fro']:.3f} & {r['all_positive_sign_agreement']:.3f} \\\\\n"
text+=r'''\bottomrule\end{tabular}\end{center}
Each row averages all 16 refits, using the same observed histories, scales, covariates and penalty-selection rule. The always-positive benchmark is the proportion of positive off-diagonal entries, so its high agreement at the lower quantile explains why a high signed-edge score alone is weak evidence of preserved structure. Median and upper-quantile rankings overlap substantially with lower-tail rankings but are not identical. Quantile-specific association is not causal transmission, nor does it by itself identify a copula mechanism.

The reversal control jointly reverses all ten assets within every observed complete 168-hour path. Forward and reversed networks both use $144$ eligible rows per path. It preserves marginal quantiles, within-path return and squared-return autocorrelations, contemporaneous correlations and weighted sums over the implemented 1/24/168-hour horizons. The maximum absolute discrepancy across all six implemented conventional summaries and all 16 dates is $6.35\times10^{-16}$ (rounding upward). It changes the ordering relevant to the predetermined state variables. It does not change the synchronous cross-sectional copula and is therefore separate from the fixed-marginal copula control.

\begin{center}\small
\textbf{Table N2.} Reversed versus forward observed-week networks\\[5pt]
\begin{tabular}{rrrrr}\toprule
Quantile & Top-three overlap & Score correlation & Relative Frobenius & Changed sets (of 16)\\\midrule
'''
for r in s['reversal_means']:
    changed=s['reversal_changed_top3'][str(r['tau'])]
    text+=f"{r['tau']:.2f} & {r['N_top3']:.4f} & {r['N_spearman']:.3f} & {r['N_fro']:.3f} & {changed} \\\\\n"
text+=r'''\bottomrule\end{tabular}\end{center}
The lower-tail top-three set changes at five dates, while all six summaries are invariant to numerical precision. This establishes that those finite summaries do not uniquely determine the estimated ranking in this controlled construction. It is not an additional count of panels failing the empirical network band: no matched rejection band is constructed for the reversal intervention, and the forward reference is the complete-week panel rather than the original uninterrupted history. The primary comparison still has zero of 480 panels in the joint-conventional-pass/network-fail cell. In the separately reported equal-week sensitivity, one GARCH-t panel occupies that cell; a single observation is not evidence about a general frequency of failure.
\endgroup
'''
(HERE/'supplement.tex').write_text(text)
print(HERE/'supplement.tex')
