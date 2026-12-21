"""The shapes every part of Belegt agrees on.

Changes here come alone, in their own pull request, because every part builds against it.
"""

from collections.abc import Sequence
from typing import Any, Literal, Protocol

from pydantic import BaseModel


class Passage(BaseModel):
    """One piece of a document that can be found and quoted."""

    id: str  # unique and stable between runs, e.g. "nis2:art23:4a"
    doc_id: str
    section: str  # as a reader would cite it: "Art. 23", "§ 34", "Anhang I"
    point: str = ""  # "Abs. 4 lit. a", or "" for a whole section
    heading: str = ""
    text: str
    page_start: int | None = None  # 1 = first page of the file. None if it has no pages
    page_end: int | None = None


class Hit(BaseModel):
    passage: Passage
    score: float  # higher is better. Only comparable within one search


class Citation(BaseModel):
    passage_id: str
    doc_id: str
    doc_title: str
    section: str
    point: str
    page: int | None
    quote: str  # copied word for word from the passage


class Answer(BaseModel):
    question: str
    # "not_found" is a real answer: the documents don't say. It has no citations.
    status: Literal["answered", "not_found"]
    text: str
    citations: list[Citation]
    model: str
    seconds: float


class Searcher(Protocol):
    def search(
        self, question: str, k: int = 5, doc_ids: Sequence[str] | None = None
    ) -> list[Hit]: ...


class ChatModel(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]: ...


class EmbedModel(Protocol):
    name: str
    dim: int

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


class Answerer(Protocol):
    def ask(
        self, question: str, model: str | None = None, doc_ids: Sequence[str] | None = None
    ) -> Answer: ...
