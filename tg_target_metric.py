"""Common yardstick: Tail-GAN's own training target evaluated for every generator.

For each refit date, the 60 benchmark strategies of the Tail-GAN reimplementation are
rebuilt deterministically (static weights from seed 12345; signal thresholds from the
first 2,000 training windows). We compute the 5% VaR and ES of their terminal 168-hour
PnL on (i) all observed overlapping 168-hour windows of the fitting window and (ii) the
pooled generated paths of each generator (seed 1), and report the mean relative error.
An MBB-168 reference (same number of paths as one generator's pooled panels) gives the
resampling-noise level. Output: outputs/tables/tg_target_metric_conf.csv
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import gens_neural as GN  # noqa: E402
from common import OUT, TAB  # noqa: E402
from evaluate_networks import TEST_DATES, VAL_DATES  # noqa: E402
from run_refit import mbb_paths, window  # noqa: E402


def var_es(p, a=0.05):
    q = np.quantile(p, a, axis=0)
    return q, np.array([p[p[:, j] <= q[j], j].mean() for j in range(p.shape[1])])


def rel_err(pf, vr, er, groups):
    vf, ef = var_es(pf)
    e = np.abs(np.r_[vf - vr, ef - er]) / np.abs(np.r_[vr, er])
    out = {"all": float(e.mean())}
    n = len(vr)
    for g, idx in groups.items():
        out[g] = float(np.mean(np.r_[e[:n][idx], e[n:][idx]]))
    return out


# Measure strategy VaR/ES discrepancies for each generator and the bootstrap reference.


def main():
    rows = []
    for d in VAL_DATES + TEST_DATES:
        od = OUT / "refits" / "conf" / d
        if not (od / "reference.pkl").exists():
            continue
        x, seg, s, cols, _ = window("conf", d)
        Wn = GN.training_windows(x, seg)
        st = GN.Strategies(len(cols), Wn)
        N = len(cols)
        groups = {
            "buy-and-hold": np.arange(N),
            "static long-short": np.arange(N, N + 30),
            "mean-reversion": np.arange(N + 30, N + 30 + N),
            "trend-following": np.arange(N + 30 + N, N + 30 + 2 * N),
        }
        with torch.no_grad():
            pr = torch.cat(
                [
                    st.pnl(torch.tensor(Wn[i : i + 2000]))
                    for i in range(0, len(Wn), 2000)
                ]
            ).numpy()
        vr, er = var_es(pr)
        for g in ("SB", "GARCH", "TG", "TG3", "DDPM"):
            f = od / f"paths_{g}_s1.npz"
            if not f.exists():
                continue
            P = np.load(f)["P"]
            with torch.no_grad():
                pf = st.pnl(torch.tensor(P)).numpy()
            rows.append(
                {
                    "date": d,
                    "gen": g,
                    "n_paths": len(P),
                    "strategy_set": "v2",
                    **rel_err(pf, vr, er, groups),
                }
            )
        rng = np.random.default_rng(99)
        Pm = mbb_paths(x, seg, len(P), rng)
        with torch.no_grad():
            pm = st.pnl(torch.tensor(Pm)).numpy()
        rows.append(
            {
                "date": d,
                "gen": "MBB",
                "n_paths": len(Pm),
                "strategy_set": "v2",
                **rel_err(pm, vr, er, groups),
            }
        )
        # author-aligned strategy set (v3): raw-return increments, Cap = 10, hysteresis rules
        from audit_gens_tailgan_v3 import StrategiesV3, target_error, var_es_np

        inc = (Wn * s).astype(np.float32)
        st3 = StrategiesV3(len(cols), Wn.shape[1], inc)
        with torch.no_grad():
            pr3 = torch.cat(
                [
                    st3.pnl(torch.tensor(inc[i : i + 2000]))
                    for i in range(0, len(inc), 2000)
                ]
            ).numpy()
        v3r, e3r = var_es_np(pr3)
        for g in ("SB", "GARCH", "TG", "TG3", "DDPM", "MBB"):
            if g == "MBB":
                P3 = Pm
            else:
                f = od / f"paths_{g}_s1.npz"
                if not f.exists():
                    continue
                P3 = np.load(f)["P"]
            with torch.no_grad():
                pf3 = torch.cat(
                    [
                        st3.pnl(torch.tensor((P3[i : i + 2000] * s).astype(np.float32)))
                        for i in range(0, len(P3), 2000)
                    ]
                ).numpy()
            rows.append(
                {
                    "date": d,
                    "gen": g,
                    "n_paths": len(P3),
                    "strategy_set": "v3 (author-aligned)",
                    "all": target_error(pf3, v3r, e3r),
                }
            )
        print("done", d, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "tg_target_metric_conf.csv", index=False)
    print(df.groupby(["strategy_set", "gen"])["all"].mean().round(3))


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
