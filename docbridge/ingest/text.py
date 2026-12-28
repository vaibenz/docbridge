"""Plain text and Markdown ingestion.

Sections start at Markdown headings (or at the top of the file), and each
section is chunked on sentence boundaries like PDF pages are. Chunks are cited
as `file#s2` for the second section. A heading's optional closing run of `#`s
("## Leave ##") is dropped, as Markdown does. An underlined heading ("Leave" then "=====",
or "-----") starts a section too. A `#` line inside a fenced code block (a shell comment,
say) is code, not a heading. A line such as "```pip install x```" is inline code, not a fence.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..models import Chunk
from .chunker import chunk_text

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*)$")
_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
# The optional closing run of #s ("## Leave ##"), which is markup, not part of the heading text.
_CLOSING = re.compile(r"(^|\s+)#+\s*$")
# The underline of a setext heading: "Leave" then "=====" (level 1) or "-----" (level 2).
_UNDERLINE = re.compile(r"^\s{0,3}(=+|-+)\s*$")
# A line that cannot be underlined into a heading: a list item, a quote, a table row or an ATX heading.
_NOT_SETEXT = re.compile(r"^\s{0,3}([-*+]\s|\d+[.)]\s|>|\||#)")


def _heading_sentence(text: str) -> str:
    text = _CLOSING.sub("", text.strip()).strip().rstrip(".")
    # "## How do I claim?" already ends a sentence, so it is not given a full stop as well.
    return text + "." if text and not text.endswith(("?", "!")) else text


def split_sections(text: str) -> list[str]:
    sections: list[list[str]] = [[]]
    fence = ""  # the open fence ("```" or "~~~~", say), empty outside a code block
    lines = text.splitlines()
    for n, line in enumerate(lines):
        f = _FENCE.match(line)
        # A backtick fence's info string cannot hold a backtick (CommonMark 4.5), so "```pip install x```" is
        # inline code on a line of its own, not a fence. Taken as one, it opened a code block that never
        # closed, and every heading after it was read as code: the rest of the file became one section.
        if f and not fence and f.group(1)[0] == "`" and "`" in line.strip()[len(f.group(1)):]:
            f = None
        if f and not fence:
            fence = f.group(1)
        elif f and f.group(1)[0] == fence[0] and len(f.group(1)) >= len(fence) and not line.strip()[len(f.group(1)):]:
            fence = ""  # a closing fence: same character, at least as long, nothing after it
        # "Leave" then "=====" is a heading too. Missed, the "=====" reached the chunks as text and the
        # section ran into the one before it. Only a one line paragraph is taken as the heading text,
        # so a "---" under a blank line stays a rule and one under a longer paragraph is left alone.
        if (not fence and not f and n >= 1 and _UNDERLINE.match(line) and lines[n - 1].strip()
                and not _NOT_SETEXT.match(lines[n - 1]) and (n < 2 or not lines[n - 2].strip())
                and sections[-1] and sections[-1][-1] == lines[n - 1]):
            title = sections[-1].pop()
            if any(l.strip() for l in sections[-1]):
                sections.append([])
            sections[-1].append(_heading_sentence(title))
            continue
        m = None if fence or f else _HEADING.match(line)
        if m and any(l.strip() for l in sections[-1]):
            sections.append([])
        # A heading becomes its own sentence so it stays attached to its section.
        # "### system ###" must reach the screen as "system.", like "### system", not as "system ###.".
        sections[-1].append(_heading_sentence(m.group(1)) if m else line)
    return [re.sub(r"\s+", " ", " ".join(s)).strip() for s in sections if any(l.strip() for l in s)]


def load_text(path: Path, groups: tuple[str, ...], title: str = "", max_words: int = 90) -> list[Chunk]:
    chunks: list[Chunk] = []
    # utf-8-sig drops the byte order mark a Windows editor writes first; kept, it hides the first heading.
    for s, section in enumerate(split_sections(path.read_text(encoding="utf-8-sig")), start=1):
        for i, text in enumerate(chunk_text(section, max_words=max_words)):
            chunks.append(Chunk(source=path.name, location=f"s{s}", index=i, text=text,
                                title=title or path.stem, groups=groups, kind="text"))
    return chunks
