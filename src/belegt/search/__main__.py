"""Fill the search index, or try one question.

uv run python -m belegt.search index eu-recht
uv run python -m belegt.search find eu-recht "Wann muss ein Hackerangriff gemeldet werden?"
"""

import argparse
import sys
from collections.abc import Sequence

from ..baseline import load_text_pack
from ..models import ModelError, ModelRegistry
from ..packs import load_pack, read_passages
from . import DEFAULT_MODE, MODES, PgSearcher, SearchError, connect, fingerprints, index


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m belegt.search")
    commands = parser.add_subparsers(dest="command", required=True)
    fill = commands.add_parser("index", help="put a pack's passages and embeddings into Postgres")
    fill.add_argument("pack")
    find = commands.add_parser("find", help="print the passages a question finds")
    find.add_argument("pack")
    find.add_argument("question")
    find.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    find.add_argument("-k", type=int, default=5)
    for command in (fill, find):
        command.add_argument("--embed", help="a model from models.toml (default: default_embed)")
    args = parser.parse_args(argv)

    pack = load_pack(args.pack)
    registry = ModelRegistry()
    titles = {d.id: d.title for d in pack.documents}
    try:
        if args.command == "index":
            passages = load_text_pack(pack) or read_passages(pack)
            model = registry.embed(args.embed)
            with connect() as conn:
                embedded = index(conn, pack.name, passages, titles, model)
            print(f"{pack.name}: {len(passages)} passages, {embedded} embedded with {model.name}")
        else:
            expected = fingerprints(load_text_pack(pack) or read_passages(pack), titles)
            model = None if args.mode == "words" else registry.embed(args.embed)
            searcher = PgSearcher(pack.name, model, args.mode, expected=expected)
            for hit in searcher.search(args.question, k=args.k):
                p = hit.passage
                print(f"{hit.score:.3f}  {p.id}  ({p.section} {p.point})".replace(" )", ")"))
    except (SearchError, ModelError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
