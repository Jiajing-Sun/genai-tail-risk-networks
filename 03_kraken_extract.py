"""Step 3: extract matched Kraken USD hourly OHLCVT files from Kraken's
official "complete history" archive without downloading the full ~9.5 GB.

Kraken publishes the archive as five byte-split parts of one ZIP file. The
server supports HTTP range requests, so we expose the concatenation of the
parts as a seekable read-only file and let `zipfile` read the central
directory and only the members we need. Each extracted member is checked
by ZIP's CRC-32 (zipfile raises on mismatch). The published part-level
SHA-256 sums cannot be checked without downloading whole parts; this is
recorded in the manifest.

Usage: python 03_kraken_extract.py            (lists candidate members)
       python 03_kraken_extract.py PAIR ...   (extracts PAIR_60.csv)
"""

from __future__ import annotations

# Dependencies and shared analysis utilities.

import io
import sys
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import RAW, TAB, sha256  # noqa: E402

BASE = (
    "https://assets.kraken.com/marketing/institutions/Kraken_OHLCVT_Full.zip.part{:02d}"
)
PARTS = 5


def head_len(url: str) -> int:
    req = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": "research-download/1.0"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


class MultiPartHTTPFile(io.RawIOBase):
    def __init__(self):
        self.urls = [BASE.format(i) for i in range(PARTS)]
        self.sizes = [head_len(u) for u in self.urls]
        self.offsets = [sum(self.sizes[:i]) for i in range(PARTS)]
        self.size = sum(self.sizes)
        self.pos = 0
        self.bytes_fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def _range(self, part, a, b):
        req = urllib.request.Request(
            self.urls[part],
            headers={"Range": f"bytes={a}-{b}", "User-Agent": "research-download/1.0"},
        )
        for k in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                self.bytes_fetched += len(data)
                return data
            except Exception:  # noqa: BLE001
                if k == 4:
                    raise

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            part = max(i for i in range(PARTS) if self.offsets[i] <= self.pos)
            local = self.pos - self.offsets[part]
            take = min(n, self.sizes[part] - local)
            out += self._range(part, local, local + take - 1)
            self.pos += take
            n -= take
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


# Read selected hourly series from the multipart Kraken archive using HTTP range requests and CRC checks.


def main(pairs):
    f = MultiPartHTTPFile()
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
    names = z.namelist()
    out = RAW / "kraken_60"
    out.mkdir(parents=True, exist_ok=True)
    (out / "_member_list.txt").write_text("\n".join(names))
    if not pairs:
        usd60 = [n for n in names if n.endswith("USD_60.csv")]
        print(len(names), "members;", len(usd60), "*USD_60.csv members")
        print(" ".join(sorted(usd60)))
        return
    rows = []
    for p in pairs:
        member = next((n for n in names if n.split("/")[-1] == f"{p}_60.csv"), None)
        if member is None:
            rows.append({"pair": p, "status": "not in archive"})
            continue
        data = z.read(member)  # CRC-32 verified by zipfile
        (out / f"{p}_60.csv").write_bytes(data)
        info = z.getinfo(member)
        rows.append(
            {
                "source": "Kraken OHLCVT complete history (zip parts 00-04, Oct 2026 release)",
                "pair": p,
                "member": member,
                "frequency": "60min",
                "bytes": len(data),
                "zip_crc32": f"{info.CRC:08x}",
                "sha256_extracted": sha256(data),
                "lines": data.count(b"\n"),
                "status": "ok (CRC-32 verified)",
                "retrieved_utc": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "url_template": BASE.replace("{:02d}", "NN"),
            }
        )
    import pandas as pd

    pd.DataFrame(rows).to_csv(TAB / "data_manifest_kraken_60.csv", index=False)
    print(
        pd.DataFrame(rows)[["pair", "status", "lines"]],
        "fetched MB",
        f.bytes_fetched / 1e6,
    )


# Execute this analysis only when launched as a script.

if __name__ == "__main__":
    main(sys.argv[1:])
