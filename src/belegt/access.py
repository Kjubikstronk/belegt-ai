"""Who may read which document. What a person may not read is left out inside the search.

Each document in pack.toml names the groups that may read it, and "everyone" opens it to all.
The demo ships with fictional roles in users.example.toml. There is no sign-in yet: a name
is believed as given. A company would take its people and groups from its sign-in and directory,
never from a file in the repository.
"""

import tomllib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from pydantic import TypeAdapter

from .packs import PACKS_DIR, Pack

EVERYONE = "everyone"  # the one group every person is in, also without a name
Users = Mapping[str, Sequence[str]]  # name -> groups


def load_users(pack: Pack, packs_dir: Path = PACKS_DIR) -> dict[str, list[str]]:
    """Use local roles if supplied. Only the demo has built-in examples."""
    file = packs_dir / pack.name / "users.toml"
    if pack.name == "demo" and not file.exists():
        file = file.with_name("users.example.toml")
    if not file.exists():
        return {}
    with file.open("rb") as f:
        return TypeAdapter(dict[str, list[str]]).validate_python(tomllib.load(f))


def groups_of(users: Users, name: str | None) -> set[str]:
    """An unknown name gets what no name gets. An error would tell which names exist."""
    return {EVERYONE, *(users.get(name, ()) if name else ())}


def readable(pack: Pack, groups: Collection[str]) -> list[str]:
    """The ids of the documents that these groups may read."""
    return [d.id for d in pack.documents if not set(d.groups).isdisjoint(groups)]


def narrow(asked: Sequence[str] | None, allowed: Sequence[str]) -> list[str]:
    """The documents to search: those asked for that may be read.

    Never None, because to a Searcher None means every document.
    """
    if asked is None:
        return list(allowed)
    return [d for d in asked if d in allowed]
