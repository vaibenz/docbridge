"""Sentence aware chunking with overlap.

Chunks are built from whole sentences up to a word budget, and each new chunk
repeats the last sentence of the previous one so an answer that straddles a
boundary is still retrievable from a single chunk.
"""

from __future__ import annotations

import re

# A full stop may be followed by a closing quote or bracket ('He said "stop." Then') and the next sentence may
# open with one ('(See below.)'), so both are allowed around the break; the lookbehinds are fixed width. A "["
# does not open a sentence, so a citation after a full stop ("long. [1] Next") stays with the sentence it cites.
_CLOSE = "\"'\u201d\u2019)]"
_OPEN = "\"'\u201c\u2018("
_SENTENCE_END = re.compile(rf"(?:(?<=[.!?])|(?<=[.!?][{re.escape(_CLOSE)}]))\s+(?=[{re.escape(_OPEN)}]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENTENCE_END.split(text) if s.strip()]


def _cap_sentence(sentence: str, max_words: int) -> list[str]:
    """A "sentence" longer than the whole budget (a PDF table flattened to text, a list with no full stops)
    is cut into consecutive runs of max_words words, so it cannot become one oversized chunk."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def chunk_text(text: str, max_words: int = 90, overlap_sentences: int = 1) -> list[str]:
    """No chunk is longer than max_words plus the overlapped sentence carried over from the one before, and
    none is contained whole in the next."""
    # A budget of 0 failed deep in _cap_sentence as "range() arg 3 must not be zero", and a negative overlap
    # sliced from the wrong end: -1 carried every sentence but the first, so chunks repeated most of the last one.
    if max_words < 1:
        raise ValueError(f"max_words must be at least 1, got {max_words}")
    if overlap_sentences < 0:
        raise ValueError(f"overlap_sentences must not be negative, got {overlap_sentences}")
    sentences = [piece for s in split_sentences(text) for piece in _cap_sentence(s, max_words)]
    chunks: list[str] = []
    current: list[str] = []
    words = 0
    for sentence in sentences:
        n = len(sentence.split())
        # A chunk of no more sentences than the overlap would be carried whole into the next one, so it is not
        # closed but grows into that one instead. Closed, it came back as a chunk the next one contained word for
        # word: a long sentence, or a 90 word piece of a flattened table, was indexed twice and could fill two of
        # the top k places with the same text.
        if current and words + n > max_words and len(current) > overlap_sentences:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            words = sum(len(s.split()) for s in current)
        current.append(sentence)
        words += n
    if current:
        tail = " ".join(current)
        if not chunks or tail != chunks[-1]:
            chunks.append(tail)
    return chunks
