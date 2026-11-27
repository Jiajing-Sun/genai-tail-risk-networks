"""Resume cell checkpoints on exactly two single-thread workers."""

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
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from multiprocessing import get_context
import ablation

def cell(job):
    rep,margin,copula=job
    ablation.CELLS=[(margin,copula)]
    ablation.run_rep(rep,5)
    return job

if __name__=='__main__':
    for rep in range(4):ablation.filter_fit(rep)
    jobs=[(r,m,c) for r in range(4) for m,c in ablation.CELLS]
    with get_context('spawn').Pool(2) as pool:
        for job in pool.imap_unordered(cell,jobs):
            print('completed cell',job,flush=True)
