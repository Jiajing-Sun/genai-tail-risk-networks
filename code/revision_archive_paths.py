"""Explicit package-local paths for the reviewer follow-up scripts."""
import os
from pathlib import Path
PACKAGE_ROOT = Path(__file__).resolve().parents[1]

def refits(*, full=False, original=False):
    if full:
        # These files are deliberately not distributed. A complete rerun or
        # externally supplied legacy archive must create this directory.
        return Path(os.environ.get("FOLLOWUP_FULL_REFITS_DIR", str(PACKAGE_ROOT / "outputs/refits")))
    if original:
        return PACKAGE_ROOT / "outputs/submitted_20261024/compact_refits"
    return Path(os.environ.get("REFITS_DIR", str(PACKAGE_ROOT / "outputs/compact_refits")))

def corrected_outputs():
    return PACKAGE_ROOT / "outputs"

def legacy_outputs():
    return PACKAGE_ROOT / "outputs/submitted_20261024"

def relative_source(path):
    path=Path(path)
    try:
        return path.relative_to(PACKAGE_ROOT)
    except ValueError:
        for label,base in (("full_refits",refits(full=True)),("refits",refits())):
            try:
                return Path("external_inputs")/label/path.relative_to(base)
            except ValueError:
                pass
        return Path("external_inputs")/path.name
