"""Evaluation harness for retrieval and answers.

Each labelled question lists the gold references (page or table row) that
contain its answer, the groups the asker belongs to, and strings the answer
must contain. Questions with no gold references are unanswerable, either
because the information does not exist or because it is restricted to a group
the asker is not in; for those the correct behaviour is to decline.

Metrics
* recall@k        share of answerable questions with a gold reference in the top k chunks
* mrr             mean reciprocal rank of the first gold chunk in the top k
* loop recall     the same after the grade and rewrite loop (chunks passed to the generator)
* answer accuracy share of answerable questions whose answer contains every expected string
* groundedness    share of answer sentences supported by the chunks they cite
* refusal accuracy share of unanswerable questions the system declined
* access leaks    retrieved chunks outside the asker's groups, in any retrieval of the loop (must be 0)
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

from .embed import normalize_tokens
from .graph import PUBLIC_GROUP, RagPipeline
from .ingest.chunker import split_sentences
from .models import Hit

# "[1]", and the grouped "[1, 3]" that the pipeline reads as both passages (graph._CITATION).
CITATION = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class EvalItem:
    id: str
    question: str
    groups: list[str]
    gold: list[str]
    expect: list[str]
    restricted: bool = False

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def load_items(path: str | Path) -> list[EvalItem]:
    items = []
    for n, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if line.strip():
            items.append(_item(json.loads(line), f"{path}:{n}"))
    # With no questions there is nothing to score: evaluate() used to get as far as the latency median of
    # no results and fail with a bare StatisticsError, after the eval command had already ingested the corpus.
    if not items:
        raise ValueError(f"{path}: no questions")
    return items


def _item(raw: object, where: str) -> EvalItem:
    """One labelled question. gold, expect and groups must be lists of strings: a plain string still
    iterates and still answers `in`, so "gold": "handbook.pdf#p12" counted a hit on handbook.pdf#p1
    (a substring), "expect": "18" passed any answer with a 1 and an 8 in it, and "groups": "hr"
    asked as the groups h and r."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: a question must be a JSON object, got {raw!r}")
    for key in ("gold", "expect", "groups"):
        value = raw.get(key)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where}: {key} must be a list of strings, got {value!r}")
    # EvalItem(**raw) raised a bare TypeError for a missing id or an unknown key (a misspelt "restriced",
    # say) that named neither the file nor the line, and took any value for the rest: a question of 42
    # failed deep inside the retriever, and "restricted": "false" was a non empty string, so true.
    unknown = sorted(set(raw) - set(EvalItem.__dataclass_fields__))
    if unknown:
        raise ValueError(f"{where}: unknown key {', '.join(map(repr, unknown))}")
    for key in ("id", "question"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f"{where}: {key} must be a non empty string, got {raw.get(key)!r}")
    if not isinstance(raw.get("restricted", False), bool):
        raise ValueError(f"{where}: restricted must be true or false, got {raw['restricted']!r}")
    return EvalItem(**raw)


def first_gold_rank(hits: Sequence[Hit], gold: Sequence[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit.chunk.ref in gold:
            return rank
    return None


def sentence_supported(sentence: str, sources: Sequence[str], threshold: float = 0.6) -> bool:
    """A sentence is supported if most of its content words appear together in one cited chunk."""
    toks = set(normalize_tokens(sentence))
    if not toks:
        return True
    return any(len(toks & set(normalize_tokens(src))) / len(toks) >= threshold for src in sources)


def groundedness(answer: str, relevant: Sequence[Hit]) -> float | None:
    """Fraction of answer sentences supported by the chunks they cite. None for declined answers."""
    # Move trailing citations inside the sentence: "long. [1] Next" becomes "long [1]. Next"
    normalised = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)", lambda m: f" {m.group(2).strip()}{m.group(1)} ", answer)
    sentences = [s for s in split_sentences(normalised) if s.strip()]
    if not sentences or not relevant:
        return None
    supported = 0
    for s in sentences:
        # A grouped "[1, 3]" cites both passages. Read as no citation, a sentence the pipeline itself
        # credits to two passages counted as unsupported, and its numbers as words it had to support.
        cited = [int(n) for group in CITATION.findall(s) for n in group.split(",") if 0 < int(n) <= len(relevant)]
        sources = [relevant[n - 1].chunk.text for n in cited] or [h.chunk.text for h in relevant]
        if cited and sentence_supported(CITATION.sub("", s), sources):
            supported += 1
    return supported / len(sentences)


@dataclass
class ItemResult:
    id: str
    question: str
    groups: list[str]
    answerable: bool
    first_pass_rank: int | None
    loop_found_gold: bool
    answer: str
    answered: bool
    correct: bool | None
    grounded: float | None
    rewrites: int
    leaks: int
    latency_ms: float
    citations: list[str] = field(default_factory=list)


def evaluate(pipeline: RagPipeline, items: Sequence[EvalItem]) -> dict:
    results: list[ItemResult] = []
    for item in items:
        first_pass = pipeline.retrieve_only(item.question, item.groups)
        out = pipeline.ask(item.question, item.groups)
        allowed = set(item.groups) | {PUBLIC_GROUP}
        # Every retrieval the loop made, not just the last: with two rewrites, a restricted chunk brought back
        # by the first rewritten query reached the grader but was never counted, and the report said 0 leaks.
        leaks = sum(1 for h in first_pass + out.searched if not (set(h.chunk.groups) & allowed))
        correct = None
        if item.answerable:
            correct = out.answered and all(e.lower() in out.answer.lower() for e in item.expect)
        results.append(ItemResult(
            id=item.id, question=item.question, groups=item.groups, answerable=item.answerable,
            first_pass_rank=first_gold_rank(first_pass, item.gold) if item.answerable else None,
            loop_found_gold=bool(first_gold_rank(out.relevant, item.gold)) if item.answerable else False,
            answer=out.answer, answered=out.answered, correct=correct,
            grounded=groundedness(out.answer, out.relevant) if out.answered else None,
            rewrites=out.rewrites, leaks=leaks, latency_ms=out.latency_ms, citations=out.citations,
        ))

    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    grounded = [r.grounded for r in results if r.grounded is not None]
    k = pipeline.k
    summary = {
        "questions": len(results),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        f"recall@{k}": _ratio(sum(r.first_pass_rank is not None for r in answerable), len(answerable)),
        "mrr": round(statistics.mean(1 / r.first_pass_rank if r.first_pass_rank else 0 for r in answerable), 3) if answerable else None,
        f"loop_recall@{k}": _ratio(sum(r.loop_found_gold for r in answerable), len(answerable)),
        "answer_accuracy": _ratio(sum(bool(r.correct) for r in answerable), len(answerable)),
        "groundedness": round(statistics.mean(grounded), 3) if grounded else None,
        "refusal_accuracy": _ratio(sum(not r.answered for r in unanswerable), len(unanswerable)),
        "access_leaks": sum(r.leaks for r in results),
        "questions_rewritten": sum(1 for r in results if r.rewrites),
        "latency_ms_p50": round(statistics.median(r.latency_ms for r in results), 1),
    }
    return {"summary": summary, "items": [asdict(r) for r in results]}


def _ratio(n: int, d: int) -> float | None:
    return round(n / d, 3) if d else None


def to_markdown(report: dict, k: int = 5) -> str:
    s = report["summary"]
    lines = ["# DocBridge evaluation", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {key} | {value} |" for key, value in s.items()]
    lines += ["", "| id | groups | first pass rank | rewrites | correct | grounded | answer |", "|---|---|---|---|---|---|---|"]
    for r in report["items"]:
        # One table row per answer: a newline in a multi line answer would end the row early.
        answer = " ".join(r["answer"].split()).replace("|", "/")
        if len(answer) > 90:
            answer = answer[:87] + "..."
        lines.append(f"| {r['id']} | {','.join(r['groups'])} | {r['first_pass_rank'] or '-'} | {r['rewrites']} | "
                     f"{'-' if r['correct'] is None else ('yes' if r['correct'] else 'no')} | "
                     f"{'-' if r['grounded'] is None else round(r['grounded'], 2)} | {answer} |")
    return "\n".join(lines) + "\n"
