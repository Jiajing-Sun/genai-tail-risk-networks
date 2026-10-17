"""Bounded supplementary analyses on saved outputs (no new model runs).

(a) Ranking-convention sensitivity (T16). Node rankings of the observed network (HN) and of each
    generator's aggregated network (seed 1) under: main convention (positive out-strength of
    coefficients estimated on window-standardised returns); raw-unit coefficients
    (beta_raw_ij = beta_ij * s_i / s_j, exact for unpenalised quantile regression, the penalty
    being inactive here); thresholded coefficients (|beta| < 0.05 set to zero; exploratory);
    unpenalised estimates (HN only, already estimated). Reported: top-3 overlap and Spearman of
    each generator with HN under the same convention, and stability of HN's top-3 across conventions.
(b) Market-state change (T17). Distance between the network estimated on the 24-month window
    before refit d (HN) and (i) the network on the following quarter (ex post), (ii) the HN of the
    next refit, compared with the bootstrap reference band for the same refit.
(c) Fig. 6: bootstrap top-3 inclusion probability by asset and refit.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import diagnostics as DG  # noqa: E402
import netlib as NL  # noqa: E402
from common import REFITS, FIG, OUT, TAB  # noqa: E402
from evaluate_networks import TEST_DATES, load_refit  # noqa: E402

LAB = {
    "SB": "Stationary bootstrap",
    "GARCH": "GJR-GARCH-t + t-copula",
    "DDPM": "Diffusion (DDPM)",
    "TG": "Tail-GAN v2 (audit)",
    "TG3": "Tail-GAN v3",
}


def conv(W, s, how):
    if how == "standardised":
        return W
    if how == "raw units":
        return W * s[:, None] / s[None, :]
    if how == "threshold |β|<0.05 → 0":
        return np.where(np.abs(W) < 0.05, 0.0, W)


# Evaluate ranking conventions and differences between historical and subsequent networks using saved results.


def main():
    convs = ["standardised", "raw units", "threshold |β|<0.05 → 0"]
    rows, hn_stab = [], []
    for d in TEST_DATES:
        ref, res = load_refit("conf", d)
        s = ref["scale"]
        Wo = ref["obs"]["W"]
        tops_hn = {}
        for cv in convs:
            Wc = conv(Wo, s, cv)
            tops_hn[cv] = set(NL.rank_nodes(Wc)[:3])
            po = NL.node_scores(Wc)[0]
            for (g, seed), r in res.items():
                if seed != 1:
                    continue
                Wg = conv(np.mean([n["W"] for n in r["nets"]], axis=0), s, cv)
                pg = NL.node_scores(Wg)[0]
                rows.append(
                    {
                        "date": d,
                        "gen": g,
                        "convention": cv,
                        "top3_overlap_with_HN": len(
                            set(NL.rank_nodes(Wg)[:3]) & tops_hn[cv]
                        ),
                        "spearman_with_HN": stats.spearmanr(pg, po)[0],
                    }
                )
        tops_hn["unpenalised"] = set(NL.rank_nodes(ref["obs_unpen"]["W"])[:3])
        hn_stab.append(
            {
                "date": d,
                **{
                    f"HN top-3 identical to main: {k}": tops_hn[k]
                    == tops_hn["standardised"]
                    for k in tops_hn
                    if k != "standardised"
                },
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "T16_ranking_conventions_long.csv", index=False)
    t = (
        df.groupby(["gen", "convention"])
        .agg(
            top3=("top3_overlap_with_HN", "mean"), spearman=("spearman_with_HN", "mean")
        )
        .unstack("convention")
    )
    out = []
    for g in [x for x in ["SB", "GARCH", "DDPM", "TG3"] if x in t.index]:
        row = {"Generator": LAB[g]}
        for cv in convs:
            row[f"Top-3 overlap with HN: {cv}"] = t.loc[g, ("top3", cv)]
            row[f"Spearman with HN: {cv}"] = t.loc[g, ("spearman", cv)]
        out.append(row)
    pd.DataFrame(out).round(2).to_csv(TAB / "T16_ranking_conventions.csv", index=False)
    hs = pd.DataFrame(hn_stab)
    hs.to_csv(TAB / "T16_HN_stability_long.csv", index=False)
    print(pd.DataFrame(out).round(2).to_string())
    print(
        "HN top-3 identical to main convention (refits of 16):",
        hs.drop(columns="date").sum().to_dict(),
    )

    # (b) market-state change
    X = pickle.load(open(OUT / "eval_extra_conf_all.pkl", "rb"))
    mrows = []
    for k, d in enumerate(TEST_DATES):
        ref, _ = load_refit("conf", d)
        Wo = ref["obs"]["W"]
        fn = pickle.load(open(REFITS / "conf" / d / "future_network.pkl", "rb"))["W"]
        a = DG.net_discrepancy(fn, Wo)
        r = {
            "date": d,
            "fro_future_vs_HN": a["N_fro"],
            "spearman_future_vs_HN": a["N_spearman"],
            "top3_future_vs_HN": a["N_top3"],
            "band_pairs_fro_q95": X[d]["bands"]["pairs"]["N_fro"].quantile(0.95),
        }
        if k + 1 < len(TEST_DATES):
            Wn = load_refit("conf", TEST_DATES[k + 1])[0]["obs"]["W"]
            b = DG.net_discrepancy(Wn, Wo)
            r.update({"fro_nextHN_vs_HN": b["N_fro"], "top3_nextHN_vs_HN": b["N_top3"]})
        mrows.append(r)
    m = pd.DataFrame(mrows)
    m.to_csv(TAB / "T17_market_state_long.csv", index=False)
    summ = pd.DataFrame(
        [
            {
                "Comparison": "Following-quarter network vs HN (ex post; 2,080–2,184 h)",
                "Refits": len(m),
                "Rel. Frobenius distance": m.fro_future_vs_HN.mean(),
                "Spearman": m.spearman_future_vs_HN.mean(),
                "Top-3 overlap": m.top3_future_vs_HN.mean(),
                "Share above bootstrap band (95%)": (
                    m.fro_future_vs_HN > m.band_pairs_fro_q95
                ).mean(),
            },
            {
                "Comparison": "HN at next refit vs HN (21 of 24 months shared)",
                "Refits": int(m.fro_nextHN_vs_HN.notna().sum()),
                "Rel. Frobenius distance": m.fro_nextHN_vs_HN.mean(),
                "Spearman": np.nan,
                "Top-3 overlap": m.top3_nextHN_vs_HN.mean(),
                "Share above bootstrap band (95%)": np.nan,
            },
            {
                "Comparison": "Two bootstrap networks of the same window (reference)",
                "Refits": len(m),
                "Rel. Frobenius distance": np.mean(
                    [X[d]["bands"]["pairs"]["N_fro"].mean() for d in TEST_DATES]
                ),
                "Spearman": np.mean(
                    [X[d]["bands"]["pairs"]["N_spearman"].mean() for d in TEST_DATES]
                ),
                "Top-3 overlap": np.mean(
                    [X[d]["bands"]["pairs"]["N_top3"].mean() for d in TEST_DATES]
                ),
                "Share above bootstrap band (95%)": np.nan,
            },
        ]
    )
    summ.round(3).to_csv(TAB / "T17_market_state.csv", index=False)
    print(summ.round(3).to_string())

    # (c) inclusion-probability figure
    incl, cols, hn = [], None, []
    for d in TEST_DATES:
        ref, _ = load_refit("conf", d)
        cols = [c.replace("USDT", "") for c in ref["cols"]]
        p = np.zeros(len(cols))
        for n in ref["mbb_nets"]:
            p[NL.rank_nodes(n["W"])[:3]] += 1
        incl.append(p / len(ref["mbb_nets"]))
        hn.append(NL.rank_nodes(ref["obs"]["W"])[:3])
    I = np.array(incl).T
    plt.rcParams.update({"font.family": "Arial", "font.size": 9})
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    im = ax.imshow(I, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for k, t in enumerate(hn):
        ax.scatter(
            [k] * 3, t, s=14, facecolors="none", edgecolors="#eb6834", linewidths=1.2
        )
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=7.5)
    ax.set_xticks(range(len(TEST_DATES)))
    ax.set_xticklabels(
        [d[2:7] for d in TEST_DATES], rotation=45, ha="right", fontsize=7
    )
    ax.set_xlabel("Refit (YY-MM)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Bootstrap top-3 inclusion probability", fontsize=8)
    fig.tight_layout()
    fig.savefig(
        FIG / "F6_reference_ranking_uncertainty.png", dpi=600, bbox_inches="tight"
    )
    fig.savefig(FIG / "F6_reference_ranking_uncertainty.pdf", bbox_inches="tight")
    print("figure saved")


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
