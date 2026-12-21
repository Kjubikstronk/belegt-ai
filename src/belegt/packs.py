"""A pack is a folder with a pack.toml: which documents there are and how to split them."""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from .contract import Passage

ROOT = Path(__file__).resolve().parents[2]
PACKS_DIR = ROOT / "packs"


class Document(BaseModel):
    id: str
    title: str
    publisher: str
    version: str  # which edition this is. Answers from an outdated law are wrong answers
    splitter: Literal["headings", "eurlex", "ris", "pdf-articles", "pages"]
    republish: bool  # may the text be committed? No default on purpose
    # Who may read it: one or more groups, and "everyone" means anybody (src/belegt/access.py).
    # No default on purpose: a forgotten line must not open a document to all.
    groups: list[str] = Field(min_length=1)
    path: str | None = None  # a text file inside the pack
    url: str | None = None  # or a download
    web_url: str | None = None  # where a person can read the original
    sha256: str | None = None
    pages: int | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "Document":
        if (self.path is None) == (self.url is None):
            raise ValueError(f"{self.id}: give either path or url")
        return self


class Pack(BaseModel):
    name: str
    title: str
    language: str
    disclaimer: str
    documents: list[Document]
    examples: list[str] = []  # questions the page offers to tap


def load_pack(name: str, packs_dir: Path = PACKS_DIR) -> Pack:
    with (packs_dir / name / "pack.toml").open("rb") as f:
        return Pack(name=name, **tomllib.load(f))


def passages_file(pack: Pack, doc: Document, root: Path = ROOT) -> Path:
    """Where a split document is kept: committed if we may republish it, else in data/."""
    base = root / "packs" / pack.name / "passages" if doc.republish else root / "data" / pack.name
    return base / f"{doc.id}.jsonl"


def read_passages(pack: Pack, root: Path = ROOT) -> list[Passage]:
    """The passages of a pack that has been split before."""
    passages = []
    for doc in pack.documents:
        file = passages_file(pack, doc, root)
        if not file.exists():
            raise FileNotFoundError(
                f"{file} is missing. Run: uv run python -m belegt.ingest {pack.name}"
            )
        # Not splitlines(): that also splits at rare characters inside a text.
        lines = file.read_text(encoding="utf-8").split("\n")
        passages += [Passage.model_validate_json(line) for line in lines if line.strip()]
    return passages
