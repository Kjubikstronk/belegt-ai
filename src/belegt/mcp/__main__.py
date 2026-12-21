"""Start the MCP server. An assistant runs this command and talks to it over stdin and stdout.

uv run python -m belegt.mcp          the laws, by meaning: needs the database and the index
uv run python -m belegt.mcp demo     the made-up house rules, by words: needs nothing

--user NAME searches as a person from the pack's users.toml. Without it: only open documents.
"""

import argparse
import sys
from collections.abc import Sequence

from ..access import groups_of, load_users
from ..baseline import KeywordSearcher, load_text_pack
from ..contract import Passage, Searcher
from ..models import ModelRegistry
from ..packs import PACKS_DIR, Pack, load_pack, read_passages
from ..search import DEFAULT_MODE, PgSearcher, fingerprints
from . import create_server


def searcher_for(pack: Pack, passages: Sequence[Passage]) -> Searcher:
    """The same split as the page: the demo needs nothing, the rest uses the search index."""
    if pack.name == "demo":
        return KeywordSearcher(passages)
    titles = {d.id: d.title for d in pack.documents}
    expected = fingerprints(passages, titles)
    return PgSearcher(pack.name, ModelRegistry().embed(), DEFAULT_MODE, expected=expected)


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m belegt.mcp")
    packs = sorted(p.parent.name for p in PACKS_DIR.glob("*/pack.toml"))
    parser.add_argument("pack", nargs="?", default="eu-recht", choices=packs)
    parser.add_argument("--user", help="a name from the pack's users.toml")
    args = parser.parse_args()
    pack = load_pack(args.pack)
    try:
        passages = load_text_pack(pack) or read_passages(pack)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)  # stdout belongs to the protocol
        return 1
    groups = groups_of(load_users(pack), args.user)
    create_server(pack, passages, searcher_for(pack, passages), groups).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
