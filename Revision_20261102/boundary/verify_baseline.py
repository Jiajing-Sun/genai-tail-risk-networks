"""Check an untouched archived SB fit using the same solver and outer path IDs."""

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
from rerun import ROOT, HERE, TEST_DATES
from run_refit import net_job
import numpy as np
import pickle

od=_archive_refits(full=True)/'conf'/TEST_DATES[0]
ref=pickle.loads((od/"reference.pkl").read_bytes())
saved=pickle.loads((od/"results_SB_s1.pkl").read_bytes())["nets"][0]
P=np.load(od/"paths_SB_s1.npz")["P"][:ref["K"]]
fit=net_job(("paths",P,ref["n_eff"],None,True,.05))
for key in ("W","lam","G","n_obs"):
    np.testing.assert_allclose(fit[key],saved[key],atol=1e-8,rtol=1e-7)
    print(key,np.max(np.abs(fit[key]-saved[key])))
