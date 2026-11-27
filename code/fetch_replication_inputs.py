"""Install saved analytical inputs from the paper's versioned release."""
from __future__ import annotations

import argparse
import hashlib
from http.client import HTTPException
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_NAME = "Online_Resource_4_Replication_package.zip"
RELEASE_URL = (
    "https://github.com/Jiajing-Sun/genai-tail-risk-networks/releases/download/"
    f"paper-v1.0.0/{ARCHIVE_NAME}"
)
ASSET_URL = "https://api.github.com/repos/Jiajing-Sun/genai-tail-risk-networks/releases/assets/799041020"
ARCHIVE_SHA256 = "5b5cacbeb730cafe63912e8916123f0fa8ed2e1da1f34649a4e6d5728ea617bb"
ARCHIVE_SIZE = 90_611_141
INPUT_DIRECTORIES = {"outputs", "Revision_20261102", "Revision_20261107"}
INPUT_SUFFIXES = {".csv", ".json", ".npz", ".pkl"}


def download_archive(archive: Path) -> None:
    urls = (ASSET_URL, RELEASE_URL, ASSET_URL)
    for attempt, url in enumerate(urls, 1):
        request = Request(url, headers={
            "Accept": "application/octet-stream",
            "User-Agent": "tail-risk-networks-replication",
        })
        try:
            with urlopen(request, timeout=30) as source, archive.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            if archive.stat().st_size != ARCHIVE_SIZE:
                raise OSError("GitHub returned an incomplete archive.")
            return
        except (OSError, HTTPException) as error:
            if attempt == len(urls):
                raise SystemExit(
                    f"Could not download {ARCHIVE_NAME}: {error}\n"
                    "Download the ZIP from the paper-v1.0.0 release and rerun with --archive."
                ) from error
            time.sleep(attempt)


def install_inputs(archive: Path) -> tuple[int, int]:
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"SHA-256 mismatch for {archive.name}. No files were installed.")

    installed = skipped = 0
    with ZipFile(archive) as package, tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        staged = Path(tmp) / "input"
        for entry in package.infolist():
            parts = PurePosixPath(entry.filename).parts
            if (
                len(parts) < 3
                or parts[0] != "replication_package"
                or parts[1] not in INPUT_DIRECTORIES
                or ".." in parts
                or PurePosixPath(entry.filename).suffix not in INPUT_SUFFIXES
                or entry.is_dir()
            ):
                continue

            target = ROOT.joinpath(*parts[1:])
            if not target.resolve().is_relative_to(ROOT):
                raise SystemExit(f"Input path points outside the checkout: {target}")
            if target.exists():
                skipped += 1
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(entry) as source, staged.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            try:
                target.hardlink_to(staged)
            except FileExistsError:
                skipped += 1
            else:
                installed += 1
            staged.unlink()

    return installed, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an already downloaded copy of Online Resource 4.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        archive = args.archive
        if archive is None:
            archive = Path(tmp) / ARCHIVE_NAME
            print(f"Downloading {ARCHIVE_NAME} from paper-v1.0.0.", flush=True)
            download_archive(archive)
        installed, skipped = install_inputs(archive)

    print(f"Installed {installed} saved input files. Kept {skipped} existing files.")


if __name__ == "__main__":
    main()
