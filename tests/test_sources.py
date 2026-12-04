import copy
import hashlib
import io
from pathlib import Path

import pytest

from roadsentinel import sources

BODY = b"pretend video bytes"
DOCS = Path(__file__).parents[1] / "docs" / "data-sources.md"


def catalogue(**changes):
    entry = {
        "id": "clip", "name": "Clip", "kind": "video", "status": "usable", "tier": "A",
        "use": "test", "licence": "CC-BY-4.0", "evidence": "record",
        "url": "https://huggingface.co/x", "notes": "none",
        "files": [{"url": "https://huggingface.co/x/clip.bin", "path": "data/clip.bin",
                   "bytes": len(BODY), "sha256": hashlib.sha256(BODY).hexdigest()}],
    }
    entry.update(changes)
    return {"checked_on": "2026-11-26", "sources": [entry]}


def serve(body):
    return lambda url: io.BytesIO(body)


def never(url):
    raise AssertionError("nothing should be downloaded")


def test_shipped_catalogue_is_valid():
    assert sources.validate(sources.load()) == []


def test_generated_document_matches_catalogue():
    assert DOCS.read_text(encoding="utf-8") == sources.markdown(sources.load())


def test_good_download_is_kept(tmp_path):
    [path] = sources.fetch("clip", tmp_path, lambda s: True, catalogue(), serve(BODY))
    assert path.read_bytes() == BODY
    assert list(path.parent.glob("*.part")) == []


@pytest.mark.parametrize("body", [BODY[:-1], BODY + b"!", b"x" * len(BODY)])
def test_wrong_download_leaves_nothing(tmp_path, body):
    with pytest.raises(sources.SourceError):
        sources.fetch("clip", tmp_path, lambda s: True, catalogue(), serve(body))
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_sha1_is_checked_too(tmp_path):
    entry = catalogue()
    entry["sources"][0]["files"][0].pop("sha256")
    entry["sources"][0]["files"][0]["sha1"] = hashlib.sha1(b"other").hexdigest()
    with pytest.raises(sources.SourceError, match="sha1"):
        sources.fetch("clip", tmp_path, lambda s: True, entry, serve(BODY))


def test_saying_no_downloads_nothing_after_showing_terms(tmp_path):
    shown = []
    result = sources.fetch("clip", tmp_path, lambda s: shown.append(s), catalogue(), never)
    assert result == []
    assert "CC-BY-4.0" in shown[0]


def test_existing_different_file_is_not_overwritten(tmp_path):
    target = tmp_path / "data" / "clip.bin"
    target.parent.mkdir()
    target.write_bytes(b"mine")
    with pytest.raises(sources.SourceError, match="not overwritten"):
        sources.fetch("clip", tmp_path, lambda s: True, catalogue(), never)
    assert target.read_bytes() == b"mine"


def test_blocked_source_cannot_be_fetched(tmp_path):
    entry = catalogue(status="blocked", tier="C")
    entry["sources"][0].pop("files")
    with pytest.raises(sources.SourceError, match="Do not use"):
        sources.fetch("clip", tmp_path, lambda s: True, entry, never)


@pytest.mark.parametrize("changes, message", [
    ({"status": "blocked", "tier": "C"}, "must not list downloadable files"),
    ({"evidence": "unconfirmed"}, "usable needs"),
    ({"tier": "C"}, "usable needs"),
    ({"status": "local_only"}, "only usable sources"),
])
def test_status_rules(changes, message):
    assert any(message in e for e in sources.validate(catalogue(**changes)))


@pytest.mark.parametrize("field, value", [
    ("path", "data/../../outside.bin"),
    ("path", "/etc/passwd"),
    ("path", "C:/outside.bin"),
    ("path", "src/roadsentinel/app.py"),
    ("url", "http://huggingface.co/x"),
    ("url", "https://huggingface.co.example.com/x"),
    ("bytes", 0),
    ("sha256", ""),
])
def test_unsafe_file_entries_are_rejected(field, value):
    entry = copy.deepcopy(catalogue())
    entry["sources"][0]["files"][0][field] = value
    assert sources.validate(entry)
