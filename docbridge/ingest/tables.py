"""Structured ingestion: table rows to chunks.

Each row becomes a self describing sentence ("site: Tuas; region: Singapore; ...")
prefixed with the table title, so it embeds well and can be cited by row.
Rows can come from a CSV file or from a BigQuery query.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from ..models import Chunk


def rows_to_chunks(rows: Iterable[dict], source: str, title: str, groups: tuple[str, ...]) -> list[Chunk]:
    """A row is cited by its first value ("row:Tuas"), or by its place among the rows ("row:#3") when that is blank. Rows that share that value (a site listed once per
    quarter, say) are told apart by index, so each keeps its own chunk id instead of overwriting the last."""
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for n, row in enumerate(rows, start=1):
        # A missing cell is None (a short CSV row, a NULL from BigQuery): leave it out rather
        # than write "None", which reads to the model as a real value.
        # A header of only spaces is as unnamed as a blank one (load_csv already skips both when it looks for
        # repeats): kept, its value reached the model with an empty label, "site: Tuas; : x; cost: 10".
        cells = [(k.strip(), str(v).strip()) for k, v in row.items()
                 if k and k.strip() and v is not None and str(v).strip()]
        if not cells:
            continue
        # The key is the first column's value. When that cell is blank the first filled cell used to stand in,
        # so a row with no site but region "Singapore" was cited as row:Singapore, as if Singapore were a site.
        # It is cited by its place among the rows instead ("row:#3"), which no value can be mistaken for.
        first = next(iter(row.values()), None)
        key = str(first).strip() if first is not None and str(first).strip() else f"#{n}"
        index = seen.get(key, 0)
        seen[key] = index + 1
        body = "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in cells)
        chunks.append(Chunk(source=source, location=f"row:{key}", index=index, text=f"{title}. {body}.",
                            title=title, groups=groups, kind="table"))
    return chunks


def load_csv(path: Path, groups: tuple[str, ...], title: str = "") -> list[Chunk]:
    # utf-8-sig drops the byte order mark Excel writes at the start of a "CSV UTF-8" file, which
    # plain utf-8 would keep as part of the first header ("\ufeffsite: Tuas" in every row).
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # DictReader keeps only the last of two columns with the same header, so "cost,cost" quietly lost
        # the first cost in every row; " cost" and "cost" both kept, but read as the same "cost: " to the model.
        names = [n.strip() for n in reader.fieldnames or [] if n and n.strip()]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"{path.name}: column {', '.join(map(repr, repeated))} appears more than once in the header")
        return rows_to_chunks(_checked_rows(reader, path.name), path.name, title or path.stem, groups)


def _checked_rows(reader: csv.DictReader, name: str) -> Iterable[dict]:
    """DictReader keeps the cells past the last header under the key None, which rows_to_chunks drops. A row
    that long is nearly always an unquoted comma inside a value ("Tuas, West,Singapore,100"), which shifts
    every later cell into the wrong column, so the model read "cost: Singapore" and lost the real cost."""
    for row in reader:
        extra = [v for v in row.get(None) or [] if v.strip()]
        if extra:
            raise ValueError(f"{name}: line {reader.line_num} has {len(extra)} more cell(s) than the header "
                             f"names; quote a value that contains a comma")
        yield row


def load_bigquery(query: str, source: str, title: str, groups: tuple[str, ...]) -> list[Chunk]:
    """Loads rows from BigQuery. Needs `pip install google-cloud-bigquery` and GCP credentials."""
    from google.cloud import bigquery

    rows = bigquery.Client().query(query).result()
    return rows_to_chunks((dict(r.items()) for r in rows), source, title, groups)
