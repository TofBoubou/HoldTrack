"""Check the download of the archives on a small local one."""

import hashlib
import zipfile

import pytest

from holdtrack import fetch_models


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_members_are_extracted_and_verified(tmp_path):
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as z:
        z.writestr("release/model.yaml", "a: 1")
        z.writestr("release/other.bin", "not wanted")
    members = {"release/model.yaml": ("reader/model.yaml", digest(b"a: 1"))}
    weights = tmp_path / "weights"
    archive = digest(source.read_bytes())
    fetch_models.fetch_archive(weights, source.as_uri(), archive, members)
    assert (weights / "reader/model.yaml").read_text() == "a: 1"
    assert [p.name for p in weights.iterdir()] == ["reader"]
    source.unlink()  # a file already present is only verified
    fetch_models.fetch_archive(weights, source.as_uri(), archive, members)
    (weights / "reader/model.yaml").write_text("a: 2")
    with pytest.raises(SystemExit):
        fetch_models.fetch_archive(weights, source.as_uri(), archive, members)


def test_every_file_has_a_digest():
    tables = fetch_models.LIGHT, fetch_models.FULL, fetch_models.MOT17, fetch_models.SPORTSMOT
    digests = [entry[-1] for table in tables for entry in table.values()]
    digests += [entry[-1] for entry in fetch_models.DIRECT.values()]
    for _, archive, members in fetch_models.ARCHIVES:
        digests += [archive, *(expected for _, expected in members.values())]
    assert all(len(d) == 64 and int(d, 16) for d in digests)


def test_a_benchmark_is_fetched_alone_or_with_the_complete_system():
    sport = set(fetch_models.SPORTSMOT)
    assert set(fetch_models.files_of()) == set(fetch_models.LIGHT)
    assert set(fetch_models.files_of(sportsmot=True)) == sport
    assert set(fetch_models.files_of(mot17=True, sportsmot=True)) == sport | set(fetch_models.MOT17)
    assert set(fetch_models.files_of(full=True, sportsmot=True)) >= sport | set(fetch_models.FULL)
