"""Validate the explicitly incomplete-at-estimation SB simulation design."""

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
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CODE=_archive_root/'code'

def validate_shortblock_qc():
    report=json.loads((HERE/'independent_shortblock_qc.json').read_text())
    assert report['status']=='passed' and len(report['checks'])==7
    for name,digest in report['source_sha256'].items():
        assert hashlib.sha256((CODE/name).read_bytes()).hexdigest()==digest, ('Stale independent QC',name)
    return report

def validate_summary():
    meta=json.loads((HERE/'summary_metadata.json').read_text())
    for key,expected in [('processed_SB_replicates',200),('estimable_SB_replicates',199),
                         ('failed_SB_replicates',1),('estimated_SB_networks',995)]:
        assert meta[key]==expected,(key,meta[key],expected)
    assert len(meta['failure_records'])==1
    failure=meta['failure_records'][0]
    assert (failure['design'],failure['n'],failure['rep'])==('B',8760,30)
    assert failure['estimation_status']=='structurally_unestimable'
    assert failure['mean_block_length']==1 and failure['networks']==0
    validate_shortblock_qc()
    return meta
