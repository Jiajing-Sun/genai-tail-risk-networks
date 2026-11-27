"""Record the small segment-boundary regression checks in machine-readable form."""
import hashlib
import io
import json
import unittest
from pathlib import Path
from common import OUT
import test_segmented_paths


def main():
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_segmented_paths)
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    source=Path(test_segmented_paths.__file__)
    report=dict(status="passed" if result.wasSuccessful() else "failed",
                tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                skipped=len(result.skipped),test_file=source.name,
                test_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                output=stream.getvalue())
    (OUT/"small_checks.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='output'}))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=="__main__":main()
