"""Catalogue of outside data, video and models, and a downloader that checks what it gets.

    python -m roadsentinel.sources list
    python -m roadsentinel.sources fetch commons-banashankari
    python -m roadsentinel.sources docs docs/data-sources.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

CATALOGUE = Path(__file__).with_name("sources.json")

STATUSES = {
    "usable": "Usable",
    "local_only": "Local testing only",
    "needs_action": "Needs action first",
    "restricted": "Restricted: experiments only",
    "blocked": "Do not use",
}
FETCHABLE = {"usable", "local_only"}
KINDS = {"dataset", "video", "model"}
TIERS = {"A", "B", "C", "S"}
# "record": we read the publisher's or host's own record. "unconfirmed": anything weaker.
EVIDENCE = {"record", "unconfirmed"}
ALLOWED_HOSTS = {"huggingface.co", "upload.wikimedia.org", "github.com"}
FILE_ROOTS = {"data", "models"}
REQUIRED = ("id", "name", "kind", "status", "tier", "use", "licence", "evidence", "url", "notes")


class SourceError(Exception):
    pass


def load(path: Path = CATALOGUE) -> dict:
    """Read the catalogue. A source with `files_from` takes its file list from a file beside it."""
    catalogue = json.loads(Path(path).read_text(encoding="utf-8"))
    for source in catalogue["sources"]:
        if "files_from" in source:
            listed = Path(path).with_name(Path(source["files_from"]).name)
            source["files"] = json.loads(listed.read_text(encoding="utf-8"))["files"]
    return catalogue


def _file_errors(file: dict) -> list[str]:
    errors = []
    parts = urllib.parse.urlsplit(file.get("url", ""))
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
        errors.append(f"file url must be https on {', '.join(sorted(ALLOWED_HOSTS))}")
    target = file.get("path", "")
    pure = PurePosixPath(target)
    if (not pure.parts or pure.parts[0] not in FILE_ROOTS or ".." in pure.parts
            or "\\" in target or ":" in target):
        errors.append(f"file path '{target}' must stay inside data/ or models/")
    if not isinstance(file.get("bytes"), int) or file["bytes"] <= 0:
        errors.append("file needs an exact size in bytes")
    digests = {name: length for name, length in (("sha256", 64), ("sha1", 40)) if file.get(name)}
    if not digests:
        errors.append("file needs a sha256 or sha1 published by its host")
    for name, length in digests.items():
        value = file[name]
        if len(value) != length or any(c not in "0123456789abcdef" for c in value):
            errors.append(f"file {name} is not a lower-case hex digest")
    return errors


def validate(catalogue: dict) -> list[str]:
    errors = []
    seen: set[str] = set()
    for source in catalogue.get("sources", []):
        name = source.get("id") or "<no id>"
        problems = [f"{key} is empty" for key in REQUIRED if not source.get(key)]
        if name in seen:
            problems.append("duplicate id")
        seen.add(name)
        status, tier = source.get("status"), source.get("tier")
        if source.get("kind") not in KINDS:
            problems.append("unknown kind")
        if status not in STATUSES:
            problems.append("unknown status")
        if tier not in TIERS:
            problems.append("unknown tier")
        if source.get("evidence") not in EVIDENCE:
            problems.append("unknown evidence level")
        if status == "usable" and (tier not in {"A", "S"} or source.get("evidence") != "record"):
            problems.append("usable needs tier A or S and a licence read from the source record")
        if status != "usable" and tier in {"A", "S"}:
            problems.append("only usable sources can be tier A or S")
        if status == "restricted" and tier != "B":
            problems.append("restricted sources are tier B")
        if source.get("files") and status not in FETCHABLE:
            problems.append(f"a source with status '{status}' must not list downloadable files")
        for file in source.get("files", []):
            problems += _file_errors(file)
        errors += [f"{name}: {problem}" for problem in problems]
    paths = [f.get("path", "").lower() for s in catalogue.get("sources", []) for f in s.get("files", [])]
    errors += [f"two files share the path {p}" for p in sorted({p for p in paths if paths.count(p) > 1})]
    return errors


def _open(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "roadsentinel-fetch/0.1"})
    return urllib.request.urlopen(request, timeout=60)


def _digests(path: Path) -> dict[str, str]:
    hashes = {"sha256": hashlib.sha256(), "sha1": hashlib.sha1()}
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            for digest in hashes.values():
                digest.update(chunk)
    return {name: digest.hexdigest() for name, digest in hashes.items()}


def _mismatch(path: Path, expected: dict) -> str | None:
    size = path.stat().st_size
    if size != expected["bytes"]:
        return f"size is {size}, expected {expected['bytes']}"
    actual = _digests(path)
    for name in ("sha256", "sha1"):
        if expected.get(name) and actual[name] != expected[name]:
            return f"{name} does not match"
    return None


def fetch_file(expected: dict, root: Path, opener=_open) -> Path:
    """Download one file. Nothing is left at the target unless size and hash both match."""
    target = root / expected["path"]
    if target.exists():
        problem = _mismatch(target, expected)
        if problem:
            raise SourceError(f"{target} already exists and differs ({problem}); not overwritten")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        received = 0
        with opener(expected["url"]) as response, open(part, "wb") as handle:
            while chunk := response.read(1 << 20):
                received += len(chunk)
                if received > expected["bytes"]:
                    raise SourceError(f"{expected['url']} is larger than expected")
                handle.write(chunk)
        problem = _mismatch(part, expected)
        if problem:
            raise SourceError(f"{expected['url']}: {problem}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def find(catalogue: dict, source_id: str) -> dict:
    for source in catalogue["sources"]:
        if source["id"] == source_id:
            return source
    raise SourceError(f"no source called '{source_id}'")


def fetch(source_id: str, root: Path, confirm, catalogue: dict | None = None,
          opener=_open) -> list[Path]:
    """confirm(summary) -> bool is asked before anything is downloaded."""
    catalogue = catalogue or load()
    problems = validate(catalogue)
    if problems:
        raise SourceError("catalogue failed validation:\n" + "\n".join(problems))
    source = find(catalogue, source_id)
    if source["status"] not in FETCHABLE:
        raise SourceError(f"{source_id}: {STATUSES[source['status']]}. {source['notes']}")
    files = source.get("files")
    if not files:
        raise SourceError(f"{source_id}: no pinned files yet. Get it from {source['url']}")
    total = sum(f["bytes"] for f in files)
    summary = "\n".join([
        f"{source['name']} ({STATUSES[source['status']]})",
        f"Licence: {source['licence']}",
        f"Source:  {source['url']}",
        f"Note:    {source['notes']}",
        f"Files:   {len(files)}, {total / 1e6:.1f} MB",
        *[f"  {f['path']}" for f in files],
    ])
    if not confirm(summary):
        return []
    return [fetch_file(f, root, opener) for f in files]


def markdown(catalogue: dict) -> str:
    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    lines = [
        "# Outside data, video and models",
        "",
        "Generated from `src/roadsentinel/sources.json`. Edit that file, then run "
        "`python -m roadsentinel.sources docs docs/data-sources.md`.",
        "",
        f"Last checked: {catalogue['checked_on']}. This is an engineering record, not legal advice. "
        "A licence tag does not prove the uploader owned the material. A licence marked "
        "*unconfirmed* has not been read at its source.",
        "",
    ]
    for status, title in STATUSES.items():
        group = [s for s in catalogue["sources"] if s["status"] == status]
        if not group:
            continue
        lines += [f"## {title}", ""]
        for s in group:
            marker = "" if s["evidence"] == "record" else " (unconfirmed)"
            lines += [
                f"### [{s['name']}]({s['url']})",
                "",
                f"`{s['id']}` · {s['kind']} · tier {s['tier']}",
                "",
                f"- **Licence:** {cell(s['licence'])}{marker}",
                f"- **Use:** {cell(s['use'])}",
                f"- **Notes:** {cell(s['notes'])}",
                "",
            ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RoadSentinel outside sources.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    get = commands.add_parser("fetch")
    get.add_argument("source_id")
    get.add_argument("--root", type=Path, default=Path("."))
    get.add_argument("--yes", action="store_true", help="skip the question after showing terms")
    docs = commands.add_parser("docs")
    docs.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        catalogue = load()
        if args.command == "list":
            for s in catalogue["sources"]:
                ready = "fetchable" if s.get("files") else ""
                print(f"{s['id']:24} {STATUSES[s['status']]:30} {ready}")
        elif args.command == "docs":
            problems = validate(catalogue)
            if problems:
                raise SourceError("\n".join(problems))
            args.output.write_text(markdown(catalogue), encoding="utf-8", newline="\n")
        else:
            def confirm(summary: str) -> bool:
                print(summary)
                return args.yes or input("Download under these terms? [y/N] ").strip().lower() == "y"

            for path in fetch(args.source_id, args.root, confirm, catalogue):
                print(f"verified {path}")
    except (SourceError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
