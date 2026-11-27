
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
df=pd.read_csv(HERE/'nonoverlap'/'sensitivity_summary.csv')
labels={'block24_asset_scaled':'24-hour blocks, asset scaling',
        'block24_coordinate_sd':'24-hour blocks, coordinate scaling',
        'block25_asset_scaled':'25-hour blocks, asset scaling',
        'block25_coordinate_sd':'25-hour blocks, coordinate scaling',
        'regression13_asset_scaled':'Regression inputs, asset scaling',
        'regression13_coordinate_sd':'Regression inputs, coordinate scaling'}
text=r'''\begingroup\color{red}
\section{Post-review energy-distance sensitivity}\label{sup:energy-sensitivity}
This experiment asks how much a finite-sample distance changes under a specified local tail perturbation, rather than calibrating the cryptocurrency reference bands. Ramdas et al. (2015) motivate investigating high-dimensional power, but do not by themselves establish poor power in this application. We simulate 100 independent 168-hour paths of ten assets, with AR coefficient 0.2 and population contemporaneous correlation 0.3. A centred negative Bernoulli shock with probability 0.02 affects the first three assets. Its amplitude is 0, 2 or 3.5. We subtract its covariance contribution from the Gaussian innovation covariance, holding the population covariance matrix fixed. This intervention changes the marginal distributions as well as downside dependence; it is not a fixed-marginal copula control. Amplitude 3.5 keeps the residual covariance positive definite.

The sample contains 600 vectors in each comparison. For each weekly path, the 24-hour windows end at hours 47, 71, 95, 119, 143 and 167 (zero-based). They are non-overlapping; omitting the earliest day makes the corresponding 25-hour windows available. Consecutive 25-hour windows share one boundary hour. The flattened vectors have 240 or 250 coordinates. The 13-dimensional alternative uses the first affected asset's current response, the other nine current returns, its lagged return, the lagged equal-weighted market return and the preceding 24-hour market RMS. This is that response equation's actual information set; it is not a pooled test over all ten equations. All variables respect path boundaries.

We compare scaling by known unit population asset standard deviations with scaling each coordinate by a separate training sample's standard deviation. An independent 200-pair null simulation supplies the 95th-percentile distance cutoff. A further 100 independent pairs at each amplitude estimate its exceedance rate. The 95\% Wilson intervals below condition on the estimated cutoff; uncertainty in the 200-pair cutoff is not propagated. They are Monte Carlo intervals for this experiment, not confidence statements about market-data test power. A preliminary overlapping-anchor variant is retained in the archive and is not pooled with the non-overlapping results reported here.

\begin{center}\small
\textbf{Table E1.} Distance-cutoff exceedance under the known-process perturbation\\[5pt]
\begin{tabular}{p{6.0cm}rrrr}
\toprule
Representation & Null & $a=2$ & $a=3.5$ & 95\% interval at $a=3.5$\\
\midrule
'''
for key,label in labels.items():
    a=df[df.metric==key].set_index('amplitude')
    r=a.loc[3.5]
    text+=f"{label} & {a.loc[0,'exceedance_rate']:.2f} & {a.loc[2,'exceedance_rate']:.2f} & {r.exceedance_rate:.2f} & [{r.wilson_lo:.3f}, {r.wilson_hi:.3f}] \\\\\n"
text+=r'''\bottomrule
\end{tabular}
\end{center}
All cells use 100 independent evaluation pairs and the same independently calibrated cutoff for their representation. At the strongest perturbation, mean correlation among the three affected assets is 0.2992, versus 0.3001 under the null. Their mean joint probability of two returns being below their respective marginal 5th percentiles rises from 0.00709 to 0.02074. Their mean 1st percentile changes from -2.323 to -3.349, and their mean 5th percentile from -1.644 to -1.570, confirming that margins are not preserved.

The high-dimensional block distances exceed their cutoff only 4--6\% of the time under this perturbation, against 6--7\% under the independent null evaluation. Regression-input distances raise this to 19--22\%, against 7--8\% under the null, but still miss most perturbed comparisons. Thus a favourable distance band in this finite experiment can reflect limited sensitivity to a local tail change. The result does not imply that all energy-distance procedures are insensitive, nor that the empirical GARCH discrepancy has this exact mechanism. The code, frozen design, calibration draws, evaluation draws and achieved discrepancies are in \path|Revision_20261107/energy_sensitivity/|.
\endgroup
'''
(HERE/'supplement.tex').write_text(text)
print('Wrote',HERE/'supplement.tex')
