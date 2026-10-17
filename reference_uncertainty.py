"""Top-three sets of generated networks judged against the bootstrap distribution of the
observed network's top-three set (16 test refits).

For each refit: the 100 MBB-168 bootstrap networks of the observed window give
  * the frequency of every top-three set, and
  * each asset's top-three inclusion probability.
For the observed network (HN) and each generator's aggregated network (seed 1) we report
  * the bootstrap frequency of its top-three set (0 = never produced by the bootstrap),
  * the mean bootstrap inclusion probability of its three assets,
  * whether every one of its assets has inclusion probability >= 0.10.
Descriptive only: bootstrap frequencies of non-smooth ranking functionals are not calibrated
probabilities. Output: outputs/tables/T11_reference_uncertainty.csv and _long.csv
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import netlib as NL  # noqa: E402
from common import OUT, TAB  # noqa: E402
from evaluate_networks import TEST_DATES, load_refit  # noqa: E402

LAB = {
    "HN": "Observed network (HN)",
    "SB": "Stationary bootstrap",
    "GARCH": "GJR-GARCH-t + t-copula",
    "TG": "Tail-GAN v2 (audit)",
    "TG3": "Tail-GAN v3",
    "DDPM": "Diffusion (DDPM)",
}


# Compare generated top-three sets with bootstrap selection frequencies and inclusion probabilities.


def main():
    rows = []
    for d in TEST_DATES:
        ref, res = load_refit("conf", d)
        boots = [tuple(sorted(NL.rank_nodes(n["W"])[:3])) for n in ref["mbb_nets"]]
        B = len(boots)
        setf = Counter(boots)
        incl = np.zeros(len(ref["cols"]))
        for t in boots:
            incl[list(t)] += 1
        incl /= B
        mode = setf.most_common(1)[0]
        nets = {"HN": ref["obs"]["W"]}
        for (g, seed), r in res.items():
            if seed == 1:
                nets[g] = np.mean([n["W"] for n in r["nets"]], axis=0)
        for k, W in nets.items():
            t = tuple(sorted(NL.rank_nodes(W)[:3]))
            rows.append(
                {
                    "date": d,
                    "source": k,
                    "top3": "-".join(ref["cols"][j][:-4] for j in t),
                    "set_freq_in_bootstrap": setf.get(t, 0) / B,
                    "mean_inclusion_prob": float(incl[list(t)].mean()),
                    "min_inclusion_prob": float(incl[list(t)].min()),
                    "all_assets_incl_ge_0.10": bool(incl[list(t)].min() >= 0.10),
                    "bootstrap_modal_set_freq": mode[1] / B,
                    "n_distinct_bootstrap_sets": len(setf),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "T11_reference_uncertainty_long.csv", index=False)
    agg = (
        df.groupby("source")
        .agg(
            **{
                "Refits": ("date", "count"),
                "Bootstrap frequency of the top-3 set (mean)": (
                    "set_freq_in_bootstrap",
                    "mean",
                ),
                "Refits with set never produced by bootstrap": (
                    "set_freq_in_bootstrap",
                    lambda v: int((v == 0).sum()),
                ),
                "Mean inclusion probability of chosen assets": (
                    "mean_inclusion_prob",
                    "mean",
                ),
                "Refits with an asset below 0.10 inclusion": (
                    "all_assets_incl_ge_0.10",
                    lambda v: int((~v).sum()),
                ),
            }
        )
        .reindex(
            [g for g in ["HN", "SB", "GARCH", "DDPM", "TG3"] if g in set(df.source)]
        )
        .reset_index()
    )
    agg["source"] = agg.source.map(LAB)
    agg = agg.rename(columns={"source": "Network"})
    agg.round(3).to_csv(TAB / "T11_reference_uncertainty.csv", index=False)
    print(agg.round(3).to_string())
    print(
        "bootstrap modal-set frequency: mean %.3f, range %.2f-%.2f; distinct sets per refit: mean %.1f"
        % (
            df.bootstrap_modal_set_freq.mean(),
            df.bootstrap_modal_set_freq.min(),
            df.bootstrap_modal_set_freq.max(),
            df.n_distinct_bootstrap_sets.mean(),
        )
    )


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
