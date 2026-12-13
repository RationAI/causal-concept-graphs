"""Downloading dataset archives into the project folder."""

import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path


USER_AGENT = "ccg-download"  # some servers reject urllib's default user agent


def fetch(url: str, md5: str, path: Path) -> None:
    """Stream ``url`` to ``path`` and check its MD5."""
    digest = hashlib.md5()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response, Path(path).open("wb") as file:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            file.write(chunk)
    if digest.hexdigest() != md5:
        raise RuntimeError(f"{url} has MD5 {digest.hexdigest()}, expected {md5}")


def download_archive(
    url: str,
    md5: str,
    target: Path,
    folder: str,
    finish: Callable[[Path], None] | None = None,
) -> Path:
    """Download and extract an archive to ``target`` unless it is there; return it.

    ``folder`` is the archive's top-level folder that becomes ``target``. Extraction
    happens in a temporary sibling, which ``finish`` may tidy up before the folder is
    moved into place, so an interrupted download never leaves a partial ``target``.
    """
    target = Path(target)
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".tmp-") as tmp:
        archive = Path(tmp) / "archive"
        fetch(url, md5, archive)
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zip_file:
                zip_file.extractall(tmp)
        else:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
        archive.unlink()
        if finish is not None:
            finish(Path(tmp))
        shutil.move(Path(tmp) / folder, target)
    return target
