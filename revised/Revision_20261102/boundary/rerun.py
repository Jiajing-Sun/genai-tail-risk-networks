"""Run from the project with .venv/bin/python Revision_20261102/boundary/rerun.py.
Regenerate the submitted panels exactly, recover every join, and append paths
from the continuing stream after all 10 original panels until n_eff is met.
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
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import sys
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "code"))
import netlib as NL
from gens_classic import valid_runs
from run_refit import window, H
from evaluate_networks import TEST_DATES


def draw_path(x, runs, starts, probability, rng):
    blocks = []
    lengths = []
    filled = 0
    while filled < H:
        t = rng.choice(starts)
        length = min(rng.geometric(probability), runs[t], H - filled)
        blocks.append(x[t:t + length])
        lengths.append(length)
        filled += length
    return np.concatenate(blocks).astype(np.float32), lengths


def fit_panel(job):
    path, panel, lengths, n, initial, obsweeks, initial_valid, mean_length = job
    x = panel.reshape(-1, panel.shape[-1]).astype(np.float64)
    seg = np.repeat(np.arange(len(lengths)), lengths)
    valid = np.maximum(np.asarray(lengths) - NL.BURN, 0).sum()
    keep = NL.build_design(x, seg)[-1]
    assert len(keep) == valid and valid >= n
    assert np.all(seg[keep] == seg[keep - NL.BURN])
    result = NL.estimate_network(x, seg, n_max=n)
    assert result["n_obs"] == n and np.isfinite(result["W"]).all()
    np.savez(path, **result, target=n, paths=len(panel), original_paths=initial,
             observed_weeks=obsweeks, original_rows_after_cut=initial_valid,
             segments=len(lengths), short_segments=sum(l <= NL.BURN for l in lengths),
             boundary_exclusions=len(x) - valid, final_trim=valid-n,
             mean_block_length=mean_length)
    return path.name


def jobs(date):
    source = _archive_refits(full=True)/'conf' / date
    ref = pickle.loads((source / "reference.pkl").read_bytes())
    res = pickle.loads((source / "results_SB_s1.pkl").read_bytes())
    x, seg, *_ = window("conf", date)
    runs = valid_runs(seg)
    starts = np.flatnonzero(runs > 0)
    mean_length = res["info"]["mean_block_length_h"]
    rng = np.random.default_rng(1001)
    def draw():
        return draw_path(x, runs, starts, 1 / mean_length, rng)
    orig = np.load(source / "paths_SB_s1.npz")["P"]
    K, n = ref["K"], ref["n_eff"]
    assert len(orig) == 10 * K
    groups = []
    for j in range(10):
        paths, lengths = [], []
        for i in range(K):
            p, l = draw()
            assert np.array_equal(p, orig[j*K+i]), (date, j, i)
            paths.append(p)
            lengths.extend(l)
        groups.append((paths, lengths))
    for j,(paths,lengths) in enumerate(groups):
        valid = initial_valid = sum(max(0, l-NL.BURN) for l in lengths)
        while valid < n:
            p, l = draw()
            paths.append(p)
            lengths.extend(l)
            valid += sum(max(0, h-NL.BURN) for h in l)
        target = HERE / "networks" / f"{date}_p{j}.npz"
        if not target.exists():
            yield target, np.stack(paths), lengths, n, K, ref["n_obs_paths"], initial_valid, mean_length


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        for date in TEST_DATES:
            for name in pool.map(fit_panel, jobs(date)):
                print(name, flush=True)
