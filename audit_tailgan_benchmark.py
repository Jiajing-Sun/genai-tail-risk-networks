"""Reproducible benchmark for the Tail-GAN reimplementation (v3).

Synthetic design of Cont, Cucuringu, Xu & Zhang (2026), as specified in their public
repository (generator re-written here): 5 assets with 100 time steps -
i.i.d. Gaussian, AR(1) phi = 0.5, AR(1) phi = -0.12, GARCH(1,1)-t5, GARCH(1,1)-t10;
Gaussian cross-sectional innovations with a random positive correlation matrix;
per-step volatility U(0.3, 0.5)/sqrt(250*100); each path rescaled to its target std.
Training: N_train = 50,000 paths; evaluation: 10,000 independent paths.
Metric: mean relative error of 5% VaR and ES of the strategy PnLs (Tail-GAN's own target),
for (i) Tail-GAN v3 samples, (ii) historical simulation = the training paths themselves,
(iii) the sampling floor = an independent fresh sample of the training size.
Usage: python tailgan_benchmark.py ITERS [LR_G LR_D]
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TAB  # noqa: E402
from audit_gens_tailgan_v3 import (
    StrategiesV3,
    TailGANv3,
    target_error,
    var_es_np,
)  # noqa: E402

H, N = 100, 5


def simulate(n, rng, P):
    out = np.empty((n, H, N), dtype=np.float32)
    L = np.linalg.cholesky(P["corr"])
    for k in range(n):
        r = rng.standard_normal((2 * H + 1, N)) @ L.T * P["std"]
        cols = []
        cols.append(r[1:, 0])
        for j, phi in ((1, 0.5), (2, -0.12)):
            y = np.zeros(2 * H + 1)
            for t in range(1, 2 * H + 1):
                y[t] = phi * y[t - 1] + r[t - 1, j]
            cols.append(y[1:])
        for j, df in ((3, 5), (4, 10)):
            eps = r[:, j] / np.sqrt(rng.chisquare(df, 2 * H + 1) / df)
            s2 = np.zeros(2 * H + 1)
            y = np.zeros(2 * H + 1)
            for t in range(1, 2 * H + 1):
                s2[t] = P["w"][j] + P["a"][j] * y[t - 1] ** 2 + P["b"][j] * s2[t - 1]
                y[t] = np.sqrt(s2[t]) * eps[t]
            cols.append(y[1:])
        X = np.column_stack(cols)[H:]
        out[k] = X / X.std(axis=0) * P["std"]
    return out


def diag(X, Y):
    """Scale-free diagnostics of increment paths X against reference Y (both (n, H, N)).
    marg: mean |q_X - q_Y| / |q_Y| over assets and levels 1, 5, 95, 99%;
    acf2: mean |acf_X - acf_Y| of squared increments, lags 1-5, GARCH assets (3, 4);
    ar1: |phi_X - phi_Y| of the lag-1 autocorrelation, AR assets (1, 2), averaged;
    corr: mean |rho_X - rho_Y| over asset pairs."""

    def acf(Z, k):
        Z = Z - Z.mean()
        return float(
            (Z[:, k:] * Z[:, :-k]).sum() / (Z**2).sum() * Z.shape[1] / (Z.shape[1] - k)
        )

    qs = [0.01, 0.05, 0.95, 0.99]
    qx = np.quantile(X.reshape(-1, N), qs, axis=0)
    qy = np.quantile(Y.reshape(-1, N), qs, axis=0)
    out = {"marg": float(np.mean(np.abs(qx - qy) / np.abs(qy)))}
    out["acf2"] = float(
        np.mean(
            [
                abs(acf(X[:, :, j] ** 2, k) - acf(Y[:, :, j] ** 2, k))
                for j in (3, 4)
                for k in range(1, 6)
            ]
        )
    )
    out["ar1"] = float(
        np.mean([abs(acf(X[:, :, j], 1) - acf(Y[:, :, j], 1)) for j in (1, 2)])
    )
    cx, cy = np.corrcoef(X.reshape(-1, N).T), np.corrcoef(Y.reshape(-1, N).T)
    iu = np.triu_indices(N, 1)
    out["corr"] = float(np.mean(np.abs(cx[iu] - cy[iu])))
    return out


# Run the synthetic Tail-GAN benchmark, independent evaluation, and recorded eligibility decision.


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        return main_eval()
    if len(sys.argv) > 1 and sys.argv[1] == "decide":
        return main_decide()
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    lr_g = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
    lr_d = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    out_scaling = (sys.argv[5] == "scaled") if len(sys.argv) > 5 else False
    rng = np.random.default_rng(2026)
    C = rng.uniform(0, 1, (N, N))
    C = (C + C.T) / 2
    np.fill_diagonal(C, 1)
    w, V = np.linalg.eigh(C)
    C = V @ np.diag(np.clip(w, 0.05, None)) @ V.T
    d = np.sqrt(np.diag(C))
    P = {
        "corr": C / np.outer(d, d),
        "std": rng.uniform(0.3, 0.5, N) / np.sqrt(250 * H),
        "a": rng.uniform(0.08, 0.12, N),
        "b": rng.uniform(0.825, 0.875, N),
        "w": rng.uniform(0.03, 0.07, N),
    }
    train = simulate(50000, rng, P)
    test = simulate(10000, rng, P)
    fresh = simulate(50000, rng, P)
    tg = TailGANv3(iters=iters, lr_g=lr_g, lr_d=lr_d, out_scaling=out_scaling)
    tg.fit_increments(train, seed=seed, log=lambda m: print(m, flush=True))
    st = tg.strat
    with torch.no_grad():
        pe = (
            lambda X: torch.cat(
                [
                    st.pnl(torch.tensor(X[i : i + 2000], device=tg.dev))
                    for i in range(0, len(X), 2000)
                ]
            )
            .cpu()
            .numpy()
        )  # noqa: E731
        p_test, p_train, p_fresh = pe(test), pe(train), pe(fresh)
        p_gen = pe(tg.sample_increments(50000, seed=7 + seed))
    vt, et = var_es_np(p_test)
    res = {
        "iters": iters,
        "lr_g": lr_g,
        "lr_d": lr_d,
        "seed": seed,
        "out_scaling": out_scaling,
        "best_iter": tg.info["best_iter"],
        "seconds": tg.info["seconds"],
        "TailGAN_v3_err_vs_test": target_error(p_gen, vt, et),
        "HSM_train_paths_err_vs_test": target_error(p_train, vt, et),
        "sampling_floor_fresh_err_vs_test": target_error(p_fresh, vt, et),
        "paper_reference": "Cont et al. (2026, Table 1): Tail-GAN 4.6%, HSM 3.4%, floor 3.0% (their strategy set and budget)",
    }
    print(json.dumps(res, indent=1))
    f = TAB / "tailgan_benchmark.json"
    allres = json.loads(f.read_text()) if f.exists() else []
    allres.append(res)
    f.write_text(json.dumps(allres, indent=1))


def setup():
    rng = np.random.default_rng(2026)
    C = rng.uniform(0, 1, (N, N))
    C = (C + C.T) / 2
    np.fill_diagonal(C, 1)
    w, V = np.linalg.eigh(C)
    C = V @ np.diag(np.clip(w, 0.05, None)) @ V.T
    d = np.sqrt(np.diag(C))
    P = {
        "corr": C / np.outer(d, d),
        "std": rng.uniform(0.3, 0.5, N) / np.sqrt(250 * H),
        "a": rng.uniform(0.08, 0.12, N),
        "b": rng.uniform(0.825, 0.875, N),
        "w": rng.uniform(0.03, 0.07, N),
    }
    train = simulate(50000, rng, P)
    val = simulate(
        10000, rng, P
    )  # = the "test" sample of the selection runs (same stream)
    return P, train, val


def main_eval():
    """Evaluation phase: python tailgan_benchmark.py eval ITERS LR_G LR_D SEED SCALE
    Trains on the same 50,000 training paths (times SCALE) and evaluates on an independent
    10,000-path evaluation sample (separate random stream 777, never used for selection).
    """
    iters, lr_g, lr_d, seed, scale = (
        int(sys.argv[2]),
        float(sys.argv[3]),
        float(sys.argv[4]),
        int(sys.argv[5]),
        float(sys.argv[6]),
    )
    P, train, val = setup()
    rng_e = np.random.default_rng(777)
    evals = simulate(10000, rng_e, P)
    fresh = simulate(50000, rng_e, P)
    train, evals, fresh = train * scale, evals * scale, fresh * scale
    tg = TailGANv3(iters=iters, lr_g=lr_g, lr_d=lr_d, out_scaling=True)
    tg.fit_increments(
        train.astype(np.float32), seed=seed, log=lambda m: print(m, flush=True)
    )
    gen = tg.sample_increments(50000, seed=100 + seed)
    st = tg.strat
    with torch.no_grad():
        pe = (
            lambda X: torch.cat(
                [
                    st.pnl(
                        torch.tensor(X[i : i + 2000].astype(np.float32), device=tg.dev)
                    )
                    for i in range(0, len(X), 2000)
                ]
            )
            .cpu()
            .numpy()
        )  # noqa: E731
        p_e, p_tr, p_fr, p_g = pe(evals), pe(train), pe(fresh), pe(gen)
    ve, ee = var_es_np(p_e)
    res = {
        "phase": "evaluation",
        "iters": iters,
        "lr_g": lr_g,
        "lr_d": lr_d,
        "seed": seed,
        "data_scale": scale,
        "out_scaling": True,
        "best_iter": tg.info["best_iter"],
        "seconds": tg.info["seconds"],
        "TailGAN_err_vs_eval": target_error(p_g, ve, ee),
        "HSM_err_vs_eval": target_error(p_tr, ve, ee),
        "floor_err_vs_eval": target_error(p_fr, ve, ee),
        "TailGAN_diag": diag(gen, evals),
        "HSM_diag": diag(train, evals),
        "floor_diag": diag(fresh, evals),
    }
    print(json.dumps(res, indent=1))
    f = TAB / "tailgan_benchmark_eval.json"
    allres = json.loads(f.read_text()) if f.exists() else []
    allres.append(res)
    f.write_text(json.dumps(allres, indent=1))


def main_decide():
    """Apply the prespecified pass rule to the evaluation runs (python tailgan_benchmark.py decide).
    Writes outputs/tables/tailgan_audit_decision.json if absent; otherwise checks it is reproduced.
    """
    runs = [
        r
        for r in json.loads((TAB / "tailgan_benchmark_eval.json").read_text())
        if r["data_scale"] == 1.0 and r["seed"] in (1, 2, 3)
    ]
    assert sorted(r["seed"] for r in runs) == [
        1,
        2,
        3,
    ], "need seeds 1-3 at data scale 1"
    m = {
        "mean_target_error": float(np.mean([r["TailGAN_err_vs_eval"] for r in runs])),
        "mean_marginal_quantile_error": float(
            np.mean([r["TailGAN_diag"]["marg"] for r in runs])
        ),
        "mean_correlation_error": float(
            np.mean([r["TailGAN_diag"]["corr"] for r in runs])
        ),
    }
    crit = {
        "target": m["mean_target_error"] <= 0.10,
        "marginal": m["mean_marginal_quantile_error"] <= 0.10,
        "correlation": m["mean_correlation_error"] <= 0.05,
    }
    f = TAB / "tailgan_audit_decision.json"
    if f.exists():
        old = json.loads(f.read_text())
        same = old["tg3_pass"] == all(crit.values()) and all(
            abs(old[k] - v) < 1e-12 for k, v in m.items()
        )
        print(
            json.dumps(
                {
                    **m,
                    "criteria_met": crit,
                    "pass": all(crit.values()),
                    "matches_recorded_decision": same,
                },
                indent=1,
            )
        )
        return
    from datetime import datetime, timezone

    dec = {
        "tg3_pass": all(crit.values()),
        "decided_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": "PASS iff mean over seeds 1-3 (scale 1, independent evaluation sample) of target error <= 0.10 "
        "AND marginal-quantile error <= 0.10 AND correlation error <= 0.05",
        **m,
        "criteria_met": crit,
    }
    f.write_text(json.dumps(dec, indent=1))
    print(json.dumps(dec, indent=1))


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
