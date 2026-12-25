"""Discovers sources in a folder, parses them, embeds new or changed chunks and upserts them.

Access control comes from corpus/manifest.json, which lists the groups allowed
to read each source. Sources missing from the manifest default to the most
restrictive setting (no groups), so nothing leaks by accident.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from ..embed import Embedder
from ..models import Chunk
from ..store.base import VectorStore
from .pdf import load_pdf
from .tables import load_csv
from .text import load_text
from ..security import injection_score


@dataclass
class IngestReport:
    sources: int
    chunks: int
    embedded: int
    skipped_unchanged: int
    removed: int
    quarantined: list[dict] = field(default_factory=list)


def load_manifest(folder: Path) -> dict:
    """An object mapping file names to {"groups": [...], "title": "..."}. Anything else is a mistake
    that would otherwise surface as an AttributeError mid ingest, or as a list printed into a title."""
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(manifest, dict):
        raise ValueError(f"manifest.json must be an object of file names, got {type(manifest).__name__}")
    for name, spec in manifest.items():
        if not isinstance(spec, dict):
            raise ValueError(f"manifest.json: the entry for {name} must be an object, got {spec!r}")
        # A misspelt key ("group", "Groups") was skipped without a word, so the file got no groups and was
        # hidden from everyone it was shared with, the very lock out the group name checks below refuse.
        unknown = sorted(set(spec) - {"groups", "title"})
        if unknown:
            raise ValueError(f"manifest.json: the entry for {name} has unknown key {', '.join(map(repr, unknown))}, "
                             "expected groups or title")
        if not isinstance(spec.get("title", ""), str):
            raise ValueError(f"manifest.json: title for {name} must be a string, got {spec['title']!r}")
    return manifest


def _groups(name: str, value: object) -> tuple[str, ...]:
    """A list of group names, or one name as a plain string. tuple("hr") would be ("h", "r"),
    so a string is one group; anything else is a mistake in the manifest and stops ingestion."""
    if isinstance(value, str):
        value = [value]
    if not (isinstance(value, (list, tuple)) and all(isinstance(g, str) for g in value)):
        raise ValueError(f"manifest.json: groups for {name} must be a list of group names, got {value!r}")
    # Groups are matched exactly, so "hr " or "" names a group nobody is in: a typo like that used to
    # lock the document away from the people it was shared with, with nothing to say why.
    for g in value:
        if not g.strip() or g != g.strip():
            raise ValueError(f"manifest.json: groups for {name} has a blank or padded group name {g!r}")
    return tuple(value)


def _nfc(name: str) -> str:
    return unicodedata.normalize("NFC", name)


def parse_folder(folder: Path) -> list[Chunk]:
    # Names are compared in one Unicode form. A Mac writes "é" in a file name as "e" plus a combining accent
    # (NFD), and a copy from a Mac or a zip made on one keeps that, while a manifest typed in an editor holds
    # the single "é" (NFC). The two look identical but never matched, so "Politique_congés.pdf" got no groups
    # and was hidden from everyone it was shared with.
    manifest: dict = {}
    for name, spec in load_manifest(folder).items():
        if _nfc(name) in manifest:
            raise ValueError(f"manifest.json: {name!r} is listed twice, once with its accents written another way")
        manifest[_nfc(name)] = spec
    # Hidden files are not sources: "._handbook.pdf" is the resource fork a Mac leaves when it
    # copies a folder to a share or a zip, and parsing it as a PDF would stop the whole ingest.
    paths = [p for p in sorted(folder.iterdir()) if not p.name.startswith(".") and p.is_file()]
    # Names are matched exactly, so an entry for "Employee_Handbook.pdf" gave "employee_handbook.pdf" no
    # groups and the file was hidden from everyone it was shared with. An entry that differs from an
    # unlisted file only in case is that mistake, never a file of its own, so it stops ingestion.
    names = {_nfc(p.name) for p in paths}
    unlisted = {n.casefold(): n for n in names if n not in manifest}
    for name in manifest:
        if name not in names and name.casefold() in unlisted:
            raise ValueError(f"manifest.json: entry {name!r} matches no file; the file is named "
                             f"{unlisted[name.casefold()]!r} (names are matched exactly, case included)")
    chunks: list[Chunk] = []
    for path in paths:
        spec = manifest.get(_nfc(path.name), {})
        groups = _groups(path.name, spec.get("groups", ()))
        title = spec.get("title", "")
        if path.suffix.lower() == ".pdf":
            chunks.extend(load_pdf(path, groups, title))
        elif path.suffix.lower() == ".csv":
            chunks.extend(load_csv(path, groups, title))
        elif path.suffix.lower() in (".md", ".txt"):
            chunks.extend(load_text(path, groups, title))
    return chunks


def screen(chunks: list[Chunk]) -> tuple[list[Chunk], list[dict]]:
    """Splits chunks into those safe to index and those that look like prompt injection.
    Quarantined chunks are not indexed; the report lists them for a person to review."""
    keep, held = [], []
    for c in chunks:
        # The file name is screened with the text. It reaches the model as the passage's citation
        # ("(notes.md#s1) ..."), and whoever uploads a file names it, so an instruction written as the
        # name of a file with a harmless body used to pass the screen and be put in front of the model.
        verdict = injection_score(f"{c.source}\n{c.text}")
        if verdict.suspicious:
            held.append({"chunk_id": c.chunk_id, "reasons": list(verdict.reasons), "text": c.text[:200]})
        else:
            keep.append(c)
    return keep, held


def ingest_folder(folder: str | Path, embedder: Embedder, store: VectorStore, batch_size: int = 64,
                  screening: bool = True) -> IngestReport:
    folder = Path(folder)
    chunks = parse_folder(folder)
    quarantined: list[dict] = []
    if screening:
        chunks, quarantined = screen(chunks)
    existing = store.content_hashes()
    todo = [c for c in chunks if existing.get(c.chunk_id) != c.content_hash]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        vectors = embedder.embed_documents([f"{c.title}\n{c.text}" for c in batch])
        store.upsert(batch, vectors)
    live_ids = {c.chunk_id for c in chunks}
    stale = [cid for cid in existing if cid not in live_ids]
    store.delete(stale)
    return IngestReport(
        sources=len({c.source for c in chunks}),
        chunks=len(chunks),
        embedded=len(todo),
        skipped_unchanged=len(chunks) - len(todo),
        removed=len(stale),
        quarantined=quarantined,
    )
