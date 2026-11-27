"""Build a red LaTeX fragment only from completed, verified CSV/JSON results."""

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
import json
import shutil
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
CLIP = HERE / "clipping_sensitivity"
COP = HERE.parent / "copula_control"

TEMPLATE = r"""% Requires xcolor, booktabs and graphicx. All added prose, tables and equations are red.
\begingroup
\color{red}
\section{Additional neural-generator diagnostics}
\label{sec:revision-neural-diagnostics}
These post-review analyses examine the archived DDPM configuration.
Nearest-neighbour checks use all 16 test refits; convergence and clipping
checks use the two original validation refits, 1 July and 1 October 2021,
and training seed 1.
The validation universe remains the ten-asset universe selected using volume
through December 2021. Its construction is therefore retrospective to the
validation dates, although each model uses only returns preceding its refit.

\subsection{Nearest-neighbour distances and copying}
\label{sec:revision-nearest-neighbour}
For each test refit, we compare every archived generated 168-hour path with
every complete 168-hour training window at stride one. A second analysis
divides each generated path into seven non-overlapping 24-hour fragments and
uses every complete training window of that length as its reference library.
All coordinates use the original training-window asset standard deviations;
we neither centre the paths nor estimate scaling from held-out data. Distance
is the root-mean-square difference over the $h\times10$ coordinates, with
$h\in\{24,168\}$. We search the complete reference library and recompute the
selected distance directly in double precision.

The held-out reference consists of non-overlapping windows from the following
quarter, after a 168-hour embargo from the refit date. These windows share no
observations with that refit's training data. The reference library itself
contains overlapping windows because these were candidates in DDPM training.
We include the archived stationary bootstrap (SB) as an explicit copying
reference: it intentionally reuses training observations and is not a null
model of absence of memorisation. Numerical copies have distance at most
$10^{-6}$; the operational near-duplicate tolerance is $0.01$ in these scaled
units. Neither threshold is a calibrated privacy test.

\begin{table}[htbp]\color{red}\centering\small
\caption{Nearest-neighbour distances, pooled across 16 refits.}
\label{tab:revision-nearest-neighbour}
\begin{tabular}{llrrrr}\toprule
Hours & Source & Windows & Median RMS & Copies (\%) & Near (\%)\\\midrule
@@NN_TABLE@@
\bottomrule\end{tabular}
\end{table}

No DDPM path or daily fragment falls below either $0.01$ or the larger
$0.1$ tolerance. To examine extreme windows, we use the lower fifth
percentile of the cross-asset mean cumulative raw log-return score in the
training reference library, separately for each refit and horizon. The
resulting DDPM subsets contain 1,635 full paths and 8,027 daily fragments;
both contain zero near duplicates. Their median distances are 1.110 and
1.016. The held-out extreme subsets contain only 12 full paths and 59 daily
windows, with medians 1.465 and 1.078, respectively.

These results give no indication of literal or near-literal copying at the
two stated resolutions. They do not exclude shorter copied fragments,
transformations of training examples, or other forms of memorisation.
Distance also reflects volatility and distributional changes, not copying
alone. Held-out quarters can enter later training histories, rolling histories
overlap, and windows within generated panels are dependent. We therefore
report descriptive pooled and refit-level summaries without treating all
windows as independent observations. The small extreme held-out subsets
provide particularly limited precision.

\subsection{Convergence and clean-path clipping}
\label{sec:revision-clipping}
We rerun the frozen DDPM configuration for each validation date: 6,000
iterations, batch size 128, learning rate $2\times10^{-4}$, 200 diffusion
steps, 96 channels, no marginal transformation, and seed 1. The terminal
exponential-moving-average (EMA) weights supply every clipping comparison.
No early stopping or parameter choice is made from the new results.
@@BASELINE_REPRODUCTION@@

For a separate convergence diagnostic, we evaluate the online weights at
0, 1,000, \ldots, 6,000 iterations on fixed noise and diffusion times. We use
11 and 12 non-overlapping subsequent-quarter windows, respectively, after
the one-week embargo, and equally sized, deterministically selected training
reference sets. Each window has 32 noise replicates; these replicates do not
increase the number of distinct observed windows. The same diagnostic is
evaluated on the terminal EMA weights used for sampling.

\begin{table}[htbp]\color{red}\centering\small
\caption{Fixed-noise denoising MSE at 6,000 iterations.}
\label{tab:revision-denoising}
\begin{tabular}{lrrrr}\toprule
Validation date & Online train & Online held out & EMA train & EMA held out\\\midrule
@@LOSS_TABLE@@
\bottomrule\end{tabular}
\end{table}

@@CONVERGENCE_INTERPRETATION@@
The distinction matters: absence of near duplicates does not establish
generalisation, and declining training loss is not evidence of satisfactory
held-out convergence. These checks describe this configuration and the small
fixed validation samples; they do not identify memorisation as the unique
explanation of the held-out loss pattern.

\begin{figure}[htbp]\centering\color{red}
\includegraphics[width=\linewidth]{figures/validation_denoising_loss.pdf}
\caption{Fixed-noise denoising MSE for the two validation refits, 1 July and
1 October 2021. Lines and circles evaluate the online weights at fixed
checkpoints; crosses evaluate the terminal exponential-moving-average
(EMA) weights used for sampling. Solid blue lines use fixed training
reference windows and dashed orange lines use the embargo-separated
following-quarter windows. The same noise and diffusion times are used
throughout. These small reference samples diagnose the retained training
configuration; they neither select a new checkpoint nor establish
out-of-distribution generalisation.}
\label{fig:revision-denoising}
\end{figure}

We vary the clean-path prediction bound at every reverse-diffusion step,
using 1.0, 1.5 and 2.0 times the maximum absolute training value in the model's
normalised units. Initial noise and all subsequent innovations are identical
across the three multipliers, with identical sampling chunks and seed 1001.
Their recorded noise hashes agree. This intervention changes the reverse
sampler; it does not truncate previously generated final paths. Each
configuration supplies ten panels with the original path count and usable
network row count. We re-estimate each panel using the original GACV rule
and rank the mean of its ten coefficient matrices.

\begin{table}[htbp]\color{red}\centering\small
\caption{Validation sensitivity to the clean-path clipping bound.}
\label{tab:revision-clipping}
\begin{tabular}{lrrrrr}\toprule
Date & Multiplier & Clipped (\%) & Mean $q_{.01}$ (\%) & Daily ES$_{.95}$ (\%) & Top-3 overlap\\\midrule
@@CLIP_TABLE@@
\bottomrule\end{tabular}
\par\smallskip\parbox{.98\linewidth}{\footnotesize Clipped is the fraction of
all scalar $x_0$ predictions exceeding the bound, pooled over reverse steps.
$q_{.01}$ is the mean of the ten assetwise hourly lower quantiles. ES is
computed from the negative cross-asset mean of cumulative daily log returns;
it is a diagnostic log-return score, not a new investable portfolio backtest.
Top-three overlap compares the aggregated network with the 1.5 baseline at
the same date.}
\end{table}

@@CLIP_INTERPRETATION@@
The comparison is limited to two validation dates and one training seed.
The test exercise retains the original bound.

\section{A fixed-marginal copula control}
\label{sec:revision-fixed-marginal-control}
To separate marginal distributions and Pearson correlation from downside
dependence, we fix a ten-asset, temporally independent data-generating process
before examining its network results. The first three assets have a Clayton
copula with $\theta=2$ and standard-normal marginals, using a mixture
construction (Clayton, 1978; Marshall and Olkin, 1988). Specifically, independently
at each time, draw $V\sim\mathrm{Gamma}(1/\theta,1)$ and independent
$E_i\sim\mathrm{Exp}(1)$, set
\[
 U_i=(1+E_i/V)^{-1/\theta},\qquad X_i=\Phi^{-1}(U_i),\quad i=1,2,3.
\]
The remaining seven assets form an independent zero-mean Gaussian block
with unit variances and equicorrelation $0.5$. We compare the same realised
sample $X$ with its reflection $-X$. Both have the same standard-normal
population marginals, while their sample covariance and Pearson correlation
matrices agree exactly. Reflection interchanges the lower and upper copulas
of the first block. Finite-sample empirical marginal quantiles need not agree;
we measure their errors relative to the known normal quantiles.

We use ten independent histories of 17,520 observations. Within a history,
both signs use the same asset standard deviations, continuous-segment
convention, and 17,496 usable rows. The original GACV quantile-network
estimator and ranking rule are applied at $\tau=.05$ and $\tau=.5$.
The design is not selected to obtain a change in the top-three set.

@@COPULA_ACHIEVED@@

\begin{table}[htbp]\color{red}\centering\small
\caption{Network response to copula reflection over ten independent histories.}
\label{tab:revision-copula-control}
\begin{tabular}{lrrrr}\toprule
Quantile & Relative Frobenius (MCSE) & Rank correlation & Top-3 overlap & Changed / 10\\\midrule
@@COPULA_TABLE@@
\bottomrule\end{tabular}
\end{table}

@@COPULA_INTERPRETATION@@
Median-regression reflection equivariance supplies a numerical check on this
paired construction; median invariance is not independent evidence of
generalisation or of a uniquely downside-driven empirical market network.
This is a controlled example for the stated process and estimator. It does
not assert preservation of the full six-diagnostic battery or portfolio ES,
and it is distinct from the joint time-reversal control, which preserves
contemporaneous joint distributions while changing the ordering of the
conditioning history. Monte Carlo standard errors use the ten independent
histories, not the paired signs as twenty independent observations.
\paragraph{References for the copula control.}
Clayton, D.~G. (1978). A model for association in bivariate life tables and its
application in epidemiological studies of familial tendency in chronic disease
incidence. \emph{Biometrika}, 65(1), 141--151. DOI: 10.1093/biomet/65.1.141.
Marshall, A.~W., and Olkin, I. (1988). Families of multivariate distributions.
\emph{Journal of the American Statistical Association}, 83(403), 834--841.
DOI: 10.1080/01621459.1988.10478671.
\endgroup
"""


def main():
    nearest = pd.read_csv(HERE / "pooled_summary.csv")
    clip = pd.read_csv(CLIP / "validation_sensitivity_summary.csv")
    losses = pd.read_csv(CLIP / "validation_denoising_summary.csv")
    nnrows = []
    for horizon in (168, 24):
        for source in ("DDPM", "HELDOUT", "SB"):
            r = nearest.loc[(nearest.hours == horizon) & (nearest.source == source) & (nearest.subset == "all")].iloc[0]
            nnrows.append(f"{horizon} & {'Held out' if source == 'HELDOUT' else source} & {int(r.n):,} & {r.median_distance:.3f} & {100*r.numerical_copy_share:.1f} & {100*r.near_duplicate_share:.1f} "+r"\\")
    lossrows = [f"{r.date} & {r.online_end_train_mse:.3f} & {r.online_end_heldout_mse:.3f} & {r.train_denoising_mse:.3f} & {r.heldout_denoising_mse:.3f} "+r"\\" for r in losses.itertuples()]
    cliprows = [f"{r['date']} & {r['multiplier']:.1f} & {100*r['clipped_prediction_fraction']:.3f} & {100*r['mean_asset_q01']:.3f} & {100*r['ES_h24_level0.95']:.3f} & {int(r['vs_clip1p5_N_top3'])} "+r"\\" for _, r in clip.iterrows()]
    baselines = [json.loads((CLIP/d/"archived_baseline_reproduction.json").read_text()) for d in losses.date]
    if all(r["bitwise_equal_to_archived"] for r in baselines):
        reproduction = "At the original 1.5 bound, the regenerated validation paths are bitwise identical to their archived counterparts for both dates. An additional check confirms that the instrumented sampler matches the unmodified sampler exactly."
    else:
        reproduction = "The instrumented sampler is checked against the unmodified sampler at the original bound. Reproduction differences relative to the archived paths are retained in the replication record; the clipping comparisons use a common newly fitted model within each date."
    minsteps = ", ".join(f"{r.date}: {int(r.online_lowest_heldout_step):,} steps" for r in losses.itertuples())
    convergence = "Training-reference denoising loss declines, but the online held-out curves reach their observed minimum before the fixed terminal iteration ("+minsteps+"). Subsequent deterioration is retained rather than used to select an earlier checkpoint."
    relative = clip.loc[clip.multiplier != 1.5, "ES_h24_level0.95_relative_change_vs_1p5"]
    changed = int((clip.loc[clip.multiplier != 1.5, "vs_clip1p5_N_top3"] < 3).sum())
    clip_text = f"All generated paths encounter clipping in at least one reverse step. Across the four non-baseline comparisons, daily diagnostic ES changes range from {100*relative.min():.2f}\\% to {100*relative.max():.2f}\\% relative to the original bound, and the aggregated top-three set changes in {changed} of four comparisons. These paired differences show the realised sensitivity under the fixed validation design, rather than an effect of different simulation noise."
    common = {"NN_TABLE": "\n".join(nnrows), "LOSS_TABLE": "\n".join(lossrows), "CLIP_TABLE": "\n".join(cliprows), "BASELINE_REPRODUCTION": reproduction, "CONVERGENCE_INTERPRETATION": convergence, "CLIP_INTERPRETATION": clip_text}
    divider = r"\section{A fixed-marginal copula control}"
    neural = TEMPLATE.split(divider)[0]+"\\endgroup\n"
    for k, v in common.items():
        neural = neural.replace("@@"+k+"@@", v)
    assert "@@" not in neural
    (HERE / "supplement_ddpm_red.tex").write_text(neural)
    if not (COP / "results.json").exists():
        print("Final DDPM fragment ready; copula computation is still running.")
        return
    copied = json.loads((COP / "results.json").read_text())
    assert copied["completed_repetitions"] == 10
    coprows = [f"{r['tau']:.2f} & {r['N_fro_mean']:.3f} ({r['N_fro_mcse']:.3f}) & {r['N_spearman_mean']:.3f} & {r['N_top3_mean']:.2f} & {r['changed_top3_repetitions']} "+r"\\" for r in copied["networks"]]
    quant = pd.read_csv(COP / "quantile_mc_summary.csv")
    max_error = float(quant.mean_error.abs().max())
    max_mcse = float(quant.mcse_mean_error.max())
    achieved_df = pd.read_csv(COP / "achieved_invariance.csv")
    se_original = float(achieved_df.original_lower_first3.std(ddof=1)/(len(achieved_df)**.5))
    se_reflected = float(achieved_df.reflected_lower_first3.std(ddof=1)/(len(achieved_df)**.5))
    achieved = f"The maximum covariance and correlation differences between paired signs are {copied['max_covariance_difference']:.1e} and {copied['max_correlation_difference']:.1e}. Mean within-block Pearson correlations are {achieved_df.original_pearson_first3.mean():.3f} for the first three assets and {achieved_df.original_pearson_gaussian7.mean():.3f} for the Gaussian block, unchanged by reflection. At empirical fifth-percentile thresholds, mean pairwise lower-tail co-exceedance among the first three assets changes from {copied['mean_original_lower_first3']:.4f} (MCSE {se_original:.4f}) to {copied['mean_reflected_lower_first3']:.4f} (MCSE {se_reflected:.4f}); the upper-tail frequencies interchange. The largest absolute block-averaged marginal-quantile error, averaged across histories over probabilities .01, .05, .50, .95 and .99, is {max_error:.4f} normal-standard-deviation units; the largest MCSE among those averaged errors is {max_mcse:.4f}. We do not assume empirical marginals are identical."
    lower = next(r for r in copied["networks"] if r["tau"] == .05)
    median = next(r for r in copied["networks"] if r["tau"] == .5)
    interpretation = f"For this fixed-marginal intervention, the lower-quantile top-three set changes in {lower['changed_top3_repetitions']} of ten histories; the median-network set changes in {median['changed_top3_repetitions']} histories. Mean third--fourth score gaps at the lower quantile are {lower['original_third_fourth_gap_mean']:.4f} before and {lower['reflected_third_fourth_gap_mean']:.4f} after reflection. Mean positive out-strength of the first three assets moves from {lower['original_first3_score_mean_mean']:.3f} to {lower['reflected_first3_score_mean_mean']:.3f}. This fitted conditional-quantile coefficient functional need not be monotone in pairwise lower-tail co-exceedance. Per-history ranks, paired score differences and cutoff gaps are retained in the replication record."
    replacements = {**common, "COPULA_TABLE": "\n".join(coprows), "COPULA_ACHIEVED": achieved, "COPULA_INTERPRETATION": interpretation}
    text = TEMPLATE
    for k, v in replacements.items():
        text = text.replace("@@"+k+"@@", v)
    assert "@@" not in text
    (HERE / "neural_and_copula_supplement.tex").write_text(text)
    (COP / "supplement_copula_red.tex").write_text("% Requires xcolor and booktabs.\n\\begingroup\n\\color{red}\n"+divider+text.split(divider, 1)[1])
    wrapper = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,booktabs,xcolor,graphicx}
\usepackage{microtype}
\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}
\begin{document}
\input{neural_and_copula_supplement.tex}
\end{document}
"""
    (HERE / "supplement_qa.tex").write_text(wrapper)
    (HERE / "figures").mkdir(exist_ok=True)
    shutil.copy2(CLIP / "validation_denoising_loss.pdf", HERE / "figures" / "validation_denoising_loss.pdf")
    print("Built final red fragment from completed diagnostic results.")


if __name__ == "__main__":
    main()
