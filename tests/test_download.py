import hashlib
import tarfile
import zipfile
from pathlib import Path

import pytest

from ccg.data.download import download_archive


def _archive(tmp_path: Path, kind: str) -> tuple[str, str]:
    source = tmp_path / "source" / "Data"
    source.mkdir(parents=True)
    (source / "a.txt").write_text("a")
    path = tmp_path / f"data.{kind}"
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as zip_file:
            zip_file.write(source / "a.txt", "Data/a.txt")
    else:
        with tarfile.open(path, "w:gz") as tar:
            tar.add(source, "Data")
    return path.as_uri(), hashlib.md5(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("kind", ["zip", "tgz"])
def test_download_extracts_folder(tmp_path: Path, kind: str) -> None:
    url, md5 = _archive(tmp_path, kind)
    target = tmp_path / "data" / "Data"
    assert download_archive(url, md5, target, "Data") == target
    assert (target / "a.txt").read_text() == "a"
    assert [p.name for p in target.parent.iterdir()] == ["Data"]


def test_download_checks_md5(tmp_path: Path) -> None:
    url, _ = _archive(tmp_path, "zip")
    target = tmp_path / "data" / "Data"
    with pytest.raises(RuntimeError, match="MD5"):
        download_archive(url, "0" * 32, target, "Data")
    assert not list(target.parent.iterdir())


def test_download_skips_existing(tmp_path: Path) -> None:
    target = tmp_path / "Data"
    target.mkdir()
    assert download_archive("file:///missing", "", target, "Data") == target
