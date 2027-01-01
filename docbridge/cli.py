"""Command line entry point.

    docbridge ingest corpus/
    docbridge ask "How much holiday do I get?" --groups all
    docbridge eval eval/questions.jsonl --out eval/report.md
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .embed import default_embedder
from .evaluate import evaluate, load_items, to_markdown
from .graph import RagPipeline
from .ingest.pipeline import ingest_folder
from .llm import default_llm
from .redteam import MODELS
from .store import default_store

DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "corpus"


def _positive_int(text: str) -> int:
    """-k 0 or -k -1 is refused as a usage error before the corpus is ingested."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number")
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_pipeline(corpus: Path | None = None, k: int = 5, mode: str = "hybrid") -> RagPipeline:
    embedder = default_embedder()
    store = default_store(dim=embedder.dim)
    # The in memory store starts empty in every process, so ingest on startup.
    # With pgvector this is incremental: unchanged chunks are skipped by content hash.
    ingest_folder(corpus or DEFAULT_CORPUS, embedder, store)
    return RagPipeline(store, embedder, default_llm(), k=k, mode=mode)


def parse_groups(text: str) -> list[str]:
    """"all, hr" is the groups all and hr. Split on the comma alone, the space stayed on " hr", which
    matches no group, so an HR user who typed the list naturally was told the answer was not there."""
    return [g.strip() for g in text.split(",") if g.strip()]


def parse_models(text: str) -> list[str]:
    """"echo, gemini" is the models echo and gemini. Split on the comma alone, " gemini" was not "gemini", so the
    run went to Gemini on every config without saving its progress; a typo is a usage error now."""
    models = [m.strip() for m in text.split(",") if m.strip()]
    if not models:
        raise argparse.ArgumentTypeError("no model named")
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown model(s) {', '.join(map(repr, unknown))}, "
                                         f"choose from {', '.join(MODELS)}")
    return models


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docbridge")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="parse, embed and store a folder of PDFs and CSVs")
    p_ingest.add_argument("folder", type=Path)

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--groups", default="all", help="comma separated groups the asker belongs to")
    p_ask.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p_ask.add_argument("--retriever", choices=["hybrid", "dense", "bm25"], default="hybrid")

    p_eval = sub.add_parser("eval", help="run the evaluation set")
    p_eval.add_argument("questions", type=Path)
    p_eval.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    p_eval.add_argument("--out", type=Path)
    p_eval.add_argument("-k", type=_positive_int, default=5)
    p_eval.add_argument("--retriever", choices=["hybrid", "dense", "bm25"], default="hybrid")

    p_red = sub.add_parser("redteam", help="run the prompt injection red team suite")
    p_red.add_argument("--models", type=parse_models, default="echo,offline", help="comma separated: echo, offline, gemini")
    p_red.add_argument("--out", type=Path)
    p_red.add_argument("--fresh", action="store_true", help="ignore saved progress and run every attack again")

    args = parser.parse_args(argv)
    # Gemini embeddings are cached on disk, so repeated runs and runs that hit a quota resume cheaply.
    os.environ.setdefault("DOCBRIDGE_EMBED_CACHE", str(Path.home() / ".cache" / "docbridge" / "embeddings.sqlite"))
    if args.cmd == "ingest":
        embedder = default_embedder()
        report = ingest_folder(args.folder, embedder, default_store(dim=embedder.dim))
        print(json.dumps(report.__dict__, indent=2))
    elif args.cmd == "ask":
        result = build_pipeline(args.corpus, mode=args.retriever).ask(args.question, parse_groups(args.groups))
        print(result.answer)
        for ref in result.citations:
            print(f"  source: {ref}")
        print(f"  steps: {' > '.join(result.steps)}")
    elif args.cmd == "redteam":
        from . import redteam

        # Gemini runs are slow and can be interrupted by quotas or an overloaded model, so finished
        # attacks are saved and a rerun picks up where the last one stopped.
        # Keyed by the Gemini model too, so results from two different models never mix.
        llm_model = os.environ.get("DOCBRIDGE_LLM_MODEL", "default")
        progress = (Path.home() / ".cache" / "docbridge" /
                    f"redteam-{'-'.join(args.models)}-{llm_model}.jsonl")
        if args.fresh and progress.exists():
            progress.unlink()
        uses_gemini = "gemini" in args.models
        report = redteam.run(args.models, progress=progress if uses_gemini else None)
        md = redteam.to_markdown(report)
        print(md)
        if args.out:
            args.out.write_text(md)
    elif args.cmd == "eval":
        items = load_items(args.questions)  # a bad question file fails before the corpus is ingested
        pipeline = build_pipeline(args.corpus, k=args.k, mode=args.retriever)
        report = evaluate(pipeline, items)
        print(json.dumps(report["summary"], indent=2))
        if args.out:
            args.out.write_text(to_markdown(report, args.k))
            args.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
            print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
