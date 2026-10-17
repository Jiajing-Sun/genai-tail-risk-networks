"""Export compact refit results for the replication package.

Keeps, for every panel/date, the objects needed to regenerate the paper's tables and
figures (networks, penalties, FRM values, timings, generator info, future-quarter networks)
in the same file layout as outputs/refits, but drops large arrays (generated paths and the
per-panel diagnostic blocks used by the evaluation step). Tables/figures can then be rebuilt
with REFITS_DIR=outputs/compact_refits. Re-running the *evaluation* step itself
(evaluate_networks.py) requires the full refit outputs, i.e. retraining.
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import pickle
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import OUT  # noqa: E402

SRC = OUT / "refits"
DST = OUT / "compact_refits"


def net_only(n):
    return {k: n[k] for k in ("W", "G", "lam", "n_obs") if k in n}


def frm_small(f):
    if f is None:
        return None
    return {k: f[k] for k in ("frm", "boundary_share", "version") if k in f}


# Export a smaller set of refit results containing networks and summaries rather than generated paths.


def main():
    if DST.exists():
        shutil.rmtree(DST)
    n_files = 0
    for ref_f in sorted(SRC.glob("*/*/reference.pkl")):
        od = DST / ref_f.parent.relative_to(SRC)
        od.mkdir(parents=True, exist_ok=True)
        ref = pickle.load(open(ref_f, "rb"))
        small = {
            k: ref[k]
            for k in ("n_eff", "scale", "cols", "span", "K", "n_obs_paths")
            if k in ref
        }
        small["obs"] = net_only(ref["obs"])
        small["obs_unpen"] = net_only(ref["obs_unpen"])
        small["mbb_nets"] = [net_only(n) for n in ref.get("mbb_nets", [])]
        small["frm_obs"] = frm_small(ref.get("frm_obs"))
        small["frm_mbb"] = [frm_small(f) for f in ref.get("frm_mbb", [])]
        pickle.dump(small, open(od / "reference.pkl", "wb"))
        n_files += 1
        for f in sorted(ref_f.parent.glob("results_*_s*.pkl")):
            r = pickle.load(open(f, "rb"))
            info = {k: v for k, v in r.get("info", {}).items() if k != "loss_hist"}
            if "loss_hist" in r.get("info", {}):
                info["loss_hist"] = r["info"]["loss_hist"]
            out = {
                "gen": r["gen"],
                "seed": r["seed"],
                "info": info,
                "t_fit": r.get("t_fit"),
                "t_sample": r.get("t_sample"),
                "t_net": r.get("t_net"),
                "nets": [net_only(n) for n in r["nets"]],
                "nets_common": (
                    [net_only(n) for n in r["nets_common"]]
                    if r.get("nets_common")
                    else None
                ),
                "nets_unpen": (
                    [net_only(n) for n in r["nets_unpen"]]
                    if r.get("nets_unpen")
                    else None
                ),
                "frm": [frm_small(x) for x in r["frm"]] if r.get("frm") else None,
            }
            pickle.dump(out, open(od / f.name, "wb"))
            n_files += 1
        fn = ref_f.parent / "future_network.pkl"
        if fn.exists():
            shutil.copy(fn, od / fn.name)
            n_files += 1
    size = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file())
    print(f"exported {n_files} files, {size / 1e6:.1f} MB to {DST}")


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main()
