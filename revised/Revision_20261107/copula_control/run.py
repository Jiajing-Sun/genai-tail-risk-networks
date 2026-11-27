"""Fixed-normal-marginal copula reflection control, post-review and exploratory.

Single CPU process. Frozen before results; never select a design by rank change.
"""
from __future__ import annotations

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
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
import netlib as NL
import diagnostics as DG

DESIGN = {
    "version": "2026-11-07.1", "purpose": "post-review exploratory fixed-marginal/copula control; no tuning to outcomes",
    "repetitions": 10, "observations": 17520, "assets": 10, "seed_base": 20261107500,
    "theta": 2.0, "gaussian_block_rho": .5,
    "DGP": "At each independent time, assets1-3 have a Clayton copula(theta2) via shared Gamma(shape1/theta,scale1) frailty and independent Exponential(1) variables. Uniforms are mapped through the standard normal quantile. Assets4-10 are an independent seven-dimensional zero-mean unit-variance equicorrelated Gaussian block(rho.5). Times are IID.",
    "comparison": "Same sample X versus -X; both have standard-normal population marginals, and finite-sample covariance/Pearson correlation agree exactly. Empirical marginal quantiles are only approximately equal, with errors measured against the known normal quantiles. The lower/upper copulas of the first block are interchanged.",
    "scaling": "Both signs divided by the same per-asset sample SD estimated from X; no sample centring. One continuous segment; discard first24h identically.",
    "network": "Same project GACV quantile-LASSO estimator, tau.05 and tau.5; frozen lambda grid and ranking/tie rule. No requirement that top-three membership change.",
    "outputs": "Achieved marginal-quantile errors, covariance/correlation invariance, first-block and Gaussian-block lower/upper empirical5% co-exceedance, network error/ranks/top3/score gaps, repetition-level paired differences and MCSE across the10 independent histories.",
    "limitations": "Not a claim that six conventional diagnostics or portfolio ES are preserved. Pure IID controlled process, not cryptocurrency fit or general proof of downside identifiability. Ten repetitions give limited MC precision; common X/-X are paired, never counted as independent histories."
}
QLEVELS = np.array([.01, .05, .5, .95, .99])


def generate(rep):
    rng = np.random.default_rng(DESIGN["seed_base"] + rep)
    theta, n = DESIGN["theta"], DESIGN["observations"]
    frailty = rng.gamma(shape=1/theta, scale=1, size=(n, 1))
    e = rng.exponential(size=(n, 3))
    u = np.exp(-np.log1p(e/frailty)/theta)
    assert np.all((u > 0) & (u < 1)), "Unexpected floating-point endpoint."
    first = norm.ppf(u)
    covariance = DESIGN["gaussian_block_rho"]*np.ones((7, 7)) + (1-DESIGN["gaussian_block_rho"])*np.eye(7)
    remaining = rng.normal(size=(n, 7)) @ np.linalg.cholesky(covariance).T
    x = np.column_stack([first, remaining])
    assert np.isfinite(x).all()
    return x


def coexceed(x, columns, lower=True):
    q = np.quantile(x[:, columns], .05 if lower else .95, axis=0)
    hit = x[:, columns] <= q if lower else x[:, columns] >= q
    frequency = hit.astype(float).T @ hit.astype(float)/len(x)
    return float(frequency[np.triu_indices(len(columns), 1)].mean())


def fit(rep, sign, tau, x):
    folder = HERE / "networks"
    folder.mkdir(exist_ok=True)
    target = folder / f"rep{rep:02d}_{sign}_tau{tau:.2f}.npz"
    if not target.exists():
        result = NL.estimate_network(x, np.zeros(len(x), dtype=int), tau=tau)
        assert result["n_obs"] == DESIGN["observations"]-24 and np.isfinite(result["W"]).all()
        np.savez_compressed(target, **result)
    return np.load(target)["W"]


def summarize(rows, quantiles, networks):
    df, qf, nf = pd.DataFrame(rows), pd.DataFrame(quantiles), pd.DataFrame(networks)
    df.to_csv(HERE / "achieved_invariance.csv", index=False)
    qf.to_csv(HERE / "marginal_quantile_errors.csv", index=False)
    nf.to_csv(HERE / "network_comparisons.csv", index=False)
    qs = []
    # Average assetwise error within a block first; MC units are the 10 histories.
    for key, group in qf.groupby(["sign", "quantile", "block"]):
        mean_error = group.groupby("rep").error.mean()
        rms_error = group.assign(error2=group.error**2).groupby("rep").error2.mean().pow(.5)
        qs.append(dict(zip(["sign", "quantile", "block"], key)) | {"repetitions": len(mean_error), "mean_error": float(mean_error.mean()), "mcse_mean_error": float(mean_error.std(ddof=1)/np.sqrt(len(mean_error))), "mean_within_rep_asset_rmse": float(rms_error.mean())})
    pd.DataFrame(qs).to_csv(HERE / "quantile_mc_summary.csv", index=False)
    summary = {"design": DESIGN, "completed_repetitions": len(df), "max_covariance_difference": float(df.max_covariance_difference.max()), "max_correlation_difference": float(df.max_correlation_difference.max()), "mean_original_lower_first3": float(df.original_lower_first3.mean()), "mean_reflected_lower_first3": float(df.reflected_lower_first3.mean()), "mean_original_upper_first3": float(df.original_upper_first3.mean()), "mean_reflected_upper_first3": float(df.reflected_upper_first3.mean()), "networks": [], "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "netlib_sha256": hashlib.sha256((ROOT/"code/netlib.py").read_bytes()).hexdigest()}
    for tau, group in nf.groupby("tau"):
        rec = {"tau": tau, "repetitions": len(group), "changed_top3_repetitions": int((group.N_top3 < 3).sum())}
        for key in ("N_fro", "N_spearman", "N_top3", "original_first3_score_mean", "reflected_first3_score_mean", "first3_score_mean_difference", "original_third_fourth_gap", "reflected_third_fourth_gap"):
            rec[key+"_mean"] = float(group[key].mean())
            rec[key+"_mcse"] = float(group[key].std(ddof=1)/np.sqrt(len(group)))
        summary["networks"].append(rec)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=DESIGN["repetitions"])
    args = ap.parse_args()
    assert args.reps == DESIGN["repetitions"], "The requested design fixes ten repetitions."
    design_file = HERE / "design.json"
    if design_file.exists():
        assert json.loads(design_file.read_text()) == DESIGN
    else:
        design_file.write_text(json.dumps(DESIGN, indent=2)+"\n")
    (HERE / "runtime.json").write_text(json.dumps({"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2)+"\n")
    rows, quantiles, networks = [], [], []
    for rep in range(args.reps):
        start = time.monotonic()
        x = generate(rep)
        reflected = -x
        delta_cov = float(np.max(np.abs(np.cov(x, rowvar=False)-np.cov(reflected, rowvar=False))))
        delta_corr = float(np.max(np.abs(np.corrcoef(x, rowvar=False)-np.corrcoef(reflected, rowvar=False))))
        assert delta_cov < 1e-14 and delta_corr < 1e-14
        row = {"rep": rep, "max_covariance_difference": delta_cov, "max_correlation_difference": delta_corr}
        for sign, sample in (("original", x), ("reflected", reflected)):
            correlation = np.corrcoef(sample, rowvar=False)
            for block, idx in (("first3", [0, 1, 2]), ("gaussian7", list(range(3, 10)))):
                row[sign+"_lower_"+block] = coexceed(sample, idx)
                row[sign+"_upper_"+block] = coexceed(sample, idx, lower=False)
                sub = correlation[np.ix_(idx, idx)]
                row[sign+"_pearson_"+block] = float(sub[np.triu_indices(len(idx), 1)].mean())
            actual = np.quantile(sample, QLEVELS, axis=0)
            for j in range(10):
                for k, level in enumerate(QLEVELS):
                    target = float(norm.ppf(level))
                    quantiles.append({"rep": rep, "sign": sign, "asset": j+1, "block": "first3" if j < 3 else "gaussian7", "quantile": level, "sample_quantile": actual[k, j], "normal_target": target, "error": actual[k, j]-target})
        rows.append(row)
        assert abs(row["original_lower_first3"]-row["reflected_upper_first3"]) < 1e-12
        assert abs(row["original_upper_first3"]-row["reflected_lower_first3"]) < 1e-12
        # Reflection is exact on the common training scale; do not estimate a new scale by sign.
        standardised = x/x.std(axis=0, ddof=1)
        for tau in (.05, .5):
            wa = fit(rep, "original", tau, standardised)
            wb = fit(rep, "reflected", tau, -standardised)
            ranks = {"original": NL.rank_nodes(wa), "reflected": NL.rank_nodes(wb)}
            scores = {"original": NL.node_scores(wa)[0], "reflected": NL.node_scores(wb)[0]}
            rec = {"rep": rep, "tau": tau, **DG.net_discrepancy(wb, wa)}
            for sign in ranks:
                rank, score = ranks[sign], scores[sign]
                rec[sign+"_top3"] = "|".join(str(j+1) for j in rank[:3])
                rec[sign+"_rank_all"] = "|".join(str(j+1) for j in rank)
                rec[sign+"_third_fourth_gap"] = float(score[rank[2]]-score[rank[3]])
                rec[sign+"_first3_score_mean"] = float(score[:3].mean())
                rec[sign+"_gaussian7_score_mean"] = float(score[3:].mean())
            rec["first3_score_mean_difference"] = rec["reflected_first3_score_mean"]-rec["original_first3_score_mean"]
            networks.append(rec)
        pd.DataFrame(rows).to_csv(HERE / "achieved_invariance.csv", index=False)
        pd.DataFrame(quantiles).to_csv(HERE / "marginal_quantile_errors.csv", index=False)
        pd.DataFrame(networks).to_csv(HERE / "network_comparisons.csv", index=False)
        print("rep", rep, "completed in", round(time.monotonic()-start, 2), "seconds", flush=True)
    summarize(rows, quantiles, networks)


if __name__ == "__main__":
    main()
