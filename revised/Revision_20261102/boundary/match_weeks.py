"""Equal-week sensitivity for Layer 1. Regenerate the original MBB draws
and retain the first observed-count weeks in each MBB and generator panel.
Network refits continue to use target regression rows, independently of this cap.
"""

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
from rerun import ROOT, HERE, TEST_DATES, window
import pickle
import numpy as np
import pandas as pd
import diagnostics as dg
from evaluate_networks import band_pairs
from run_refit import mbb_paths

keys = ["D_quantile","D_acf","D_acf2","D_corr","D_VaR","D_ES","D_energy24"]
rows = []
for date in TEST_DATES:
    od = _archive_refits(full=True)/'conf' / date
    ref = pickle.loads((od / "reference.pkl").read_bytes())
    x, seg, scale, *_ = window("conf",date)
    observed = ref["stats_obs"]
    weeks = ref["n_obs_paths"]
    K = ref["K"]
    weights = dg.benchmark_portfolios(len(scale))
    rng = np.random.default_rng(20261014)
    def stats(P):
        return dg.panel_stats(P[:weeks],scale,weights)
    boots = []
    for j in range(len(ref["mbb_nets"])):
        P = mbb_paths(x,seg,K,rng)
        assert np.array_equal(P.reshape(-1,240),ref["mbb_stats"][j]["blocks24"])
        boots.append(stats(P))
    cut = band_pairs(boots,dg.stat_discrepancy,n_pairs=200)[keys].quantile(.95)
    for gen in ("MBB","SB","GARCH","DDPM"):
        if gen == "MBB":
            panels = boots[:50]
        else:
            P = np.load(od/f"paths_{gen}_s1.npz")["P"]
            panels = [stats(p) for p in np.split(P,10)]
        for j,p in enumerate(panels):
            d = dg.stat_discrepancy(p,observed)
            within = {k:d[k]<=cut[k] for k in keys}
            rows.append(dict(date=date,gen=gen,panel=j,weeks=weeks,conventional=all(within[k] for k in keys[:-1]),energy=within[keys[-1]],**within))
    print(date,flush=True)
pd.DataFrame(rows).to_csv(HERE/"matched_weeks.csv",index=False)
