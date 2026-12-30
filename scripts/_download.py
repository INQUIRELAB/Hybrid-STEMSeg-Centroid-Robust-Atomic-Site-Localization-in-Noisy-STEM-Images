"""Shared download and checksum helpers."""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, expected: str, strict: bool = True) -> str:
    digest = sha256(path)
    if digest != expected:
        msg = f"SHA-256 mismatch for {path.name}: got {digest}, expected {expected}"
        if strict:
            raise SystemExit(msg + " (use --no-verify to continue anyway)")
        print("WARNING:", msg)
    else:
        print(f"Checksum OK: {path.name}")
    return digest


def download(url: str, dest: Path) -> None:
    """Download to a temporary file, then move it into place. Skips existing files."""
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Already present: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "hybrid-stemseg-downloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(4 << 20):
                out.write(chunk)
                done += len(chunk)
                pct = f" ({100 * done / total:.0f}%)" if total else ""
                print(f"\r  {done >> 20} MiB{pct}", end="", flush=True)
            print()
            if total and done != total:
                raise OSError(f"incomplete download ({done} of {total} bytes)")
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Download failed: {exc}\nDownload {url} manually and save it as {dest}") from exc
    shutil.move(str(tmp), str(dest))
