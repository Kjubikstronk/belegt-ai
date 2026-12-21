"""Run evaluations from the command line.

uv run python -m belegt.evals demo --split dev
uv run python -m belegt.evals eu-recht --split dev
uv run python -m belegt.evals eu-recht --split dev --search both
uv run python -m belegt.evals eu-recht --split dev --search meaning --model qwen-4b
uv run python -m belegt.evals eu-recht --search meaning --model qwen-4b --searches 4 \
    --questions multi_law.jsonl
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ..agent import MAX_SEARCHES, SearchAgent
from ..answer import ModelAnswerer
from ..baseline import KeywordSearcher, QuoteBestHit, load_text_pack
from ..contract import Answerer, Searcher
from ..models import ModelError, ModelRegistry
from ..packs import load_pack, read_passages
from ..search import MODES, PgSearcher, SearchError, fingerprints
from .scorer import RESULTS_DIR, evaluate, format_report, load_questions, write_result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m belegt.evals",
        description="Run evaluation questions against a pack and write a JSON result file.",
    )
    parser.add_argument("pack", help="Pack name in packs/ and evals/ (e.g. demo, eu-recht)")
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="Question split to run. Defaults to dev; pass --split test only for final checks.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory where the run JSON file is written.",
    )
    parser.add_argument(
        "--search",
        choices=("keyword", *MODES),
        default="keyword",
        help="keyword: the baseline in memory. The others search the Postgres index.",
    )
    parser.add_argument("--embed", help="Embedding model from models.toml (default: default_embed)")
    parser.add_argument(
        "--model",
        default=None,
        help="Chat model name from models.toml. Omit to run the word-matching baseline.",
    )
    parser.add_argument(
        "--questions",
        default="questions.jsonl",
        help="Question file in evals/<pack>/, e.g. multi_law.jsonl",
    )
    parser.add_argument(
        "--searches",
        type=int,
        choices=range(1, MAX_SEARCHES + 1),
        help="Answer with the agent, searching up to this often. Needs --model. "
        "1 is one search that fills the agent's prompt, to compare with.",
    )
    parser.add_argument(
        "--no-number-check",
        action="store_true",
        help="Disable unproven_numbers check (for dev ablations only).",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        help="Override presence_penalty in request extra_body (for dev ablations).",
    )
    args = parser.parse_args(argv)
    if args.searches and not args.model:
        parser.error("--searches needs --model")

    if args.split == "test":
        print("REMINDER: Running on the held-out 'test' split. This split is not for tuning.")

    pack = load_pack(args.pack)
    try:
        passages = load_text_pack(pack) or read_passages(pack)  # what the index command reads
    except FileNotFoundError as error:
        print(str(error), file=sys.stderr)
        return 1

    questions = load_questions(args.pack, args.split, filename=args.questions)
    titles = {d.id: d.title for d in pack.documents}
    searcher: Searcher = KeywordSearcher(passages)
    searcher_name = embed_name = answerer_name = None
    try:
        registry = (
            ModelRegistry() if (args.model or args.search not in ("keyword", "words")) else None
        )
        if args.search != "keyword":
            embed = None if args.search == "words" else registry.embed(args.embed)
            embed_name = embed.name if embed else None
            searcher = PgSearcher(
                pack.name, embed, args.search, expected=fingerprints(passages, titles)
            )
            searcher_name = searcher.name
        answerer: Answerer
        answerer_name = None
        if args.searches:
            assert registry is not None
            answerer = SearchAgent(searcher, registry.chat, titles, max_searches=args.searches)
            answerer_name = f"SearchAgent, up to {args.searches} searches"
        elif args.model:
            assert registry is not None
            extra = (
                {"presence_penalty": args.presence_penalty}
                if args.presence_penalty is not None
                else None
            )
            answerer = ModelAnswerer(
                searcher,
                lambda name: registry.chat(name, extra_body=extra),
                titles,
                check_numbers=not args.no_number_check,
            )
            tags: list[str] = []
            if args.no_number_check:
                tags.append("no_number_check")
            if args.presence_penalty is not None:
                tags.append(f"presence_penalty={args.presence_penalty:g}")
            if tags:
                answerer_name = f"ModelAnswerer({', '.join(tags)})"
        else:
            answerer = QuoteBestHit(searcher, titles)
        run = evaluate(
            pack=args.pack,
            split=args.split,
            questions=questions,
            searcher=searcher,
            answerer=answerer,
            searcher_name=searcher_name,
            answerer_name=answerer_name,
            questions_file=args.questions,
            model=args.model,
            embed_model=embed_name,
        )
    except (SearchError, ModelError) as error:
        print(str(error), file=sys.stderr)
        return 1
    out = write_result(run, results_dir=args.results_dir)
    print(format_report(run))
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
