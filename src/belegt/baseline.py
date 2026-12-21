"""The simplest thing that works, with no model at all.

It keeps the page and the API usable before the real parts exist. Later it is the number to beat:
a search that can't outdo word matching isn't worth its database.
"""

import logging
import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Literal

from .contract import Answer, Citation, Hit, Passage, Searcher
from .packs import PACKS_DIR, Pack
from .trace.trace import TraceEntry

logger = logging.getLogger(__name__)


def split_headings(doc_id: str, markdown: str) -> list[Passage]:
    """Split a Markdown file at its '## 1 Title' headings."""
    passages = []
    for block in re.split(r"(?m)^## ", markdown)[1:]:
        head, _, text = block.partition("\n")
        number, _, heading = head.strip().partition(" ")
        passages.append(
            Passage(
                id=f"{doc_id}:{number}:",
                doc_id=doc_id,
                section=number,
                heading=heading,
                text=text.strip(),
            )
        )
    return passages


def load_text_pack(pack: Pack) -> list[Passage]:
    return [
        passage
        for doc in pack.documents
        if doc.path and doc.splitter == "headings"
        for passage in split_headings(
            doc.id, (PACKS_DIR / pack.name / doc.path).read_text(encoding="utf-8")
        )
    ]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 3}


class KeywordSearcher:
    def __init__(self, passages: Sequence[Passage]):
        self._passages = [(p, _words(f"{p.heading} {p.text}")) for p in passages]

    def search(self, question: str, k: int = 5, doc_ids: Sequence[str] | None = None) -> list[Hit]:
        asked = _words(question)
        hits = [
            Hit(passage=p, score=len(asked & words) / len(asked))
            for p, words in self._passages
            if asked & words and (doc_ids is None or p.doc_id in doc_ids)
        ]
        return sorted(hits, key=lambda h: -h.score)[:k]


class QuoteBestHit:
    """Answers with the best passage, word for word."""

    def __init__(
        self,
        searcher: Searcher,
        titles: dict[str, str],
        on_trace: Callable[[TraceEntry], None] | None = None,
    ):
        self._searcher = searcher
        self._titles = titles
        self._on_trace = on_trace
        self.last_trace: TraceEntry | None = None

    def ask(
        self, question: str, model: str | None = None, doc_ids: Sequence[str] | None = None
    ) -> Answer:
        start = time.perf_counter()
        hits = self._searcher.search(question, k=1, doc_ids=doc_ids)
        search_seconds = time.perf_counter() - start
        citations = [
            Citation(
                passage_id=h.passage.id,
                doc_id=h.passage.doc_id,
                doc_title=self._titles[h.passage.doc_id],
                section=h.passage.section,
                point=h.passage.point,
                page=h.passage.page_start,
                quote=h.passage.text,
            )
            for h in hits
        ]
        total_seconds = time.perf_counter() - start
        status: Literal["answered", "not_found"] = "answered" if hits else "not_found"
        entry = TraceEntry(
            timestamp=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            model="baseline",
            status=status,
            search_seconds=round(search_seconds, 4),
            model_seconds=0.0,
            total_seconds=round(total_seconds, 4),
            tokens_in=0,
            tokens_out=0,
            tries=0,
            refusals=[],
        )
        self.last_trace = entry
        if self._on_trace is not None:
            try:
                self._on_trace(entry)
            except OSError as error:
                logger.warning("Could not write trace entry: %s", error)
        return Answer(
            question=question,
            status=status,
            text=hits[0].passage.text if hits else "Dazu steht nichts in den Dokumenten.",
            citations=citations,
            model="baseline",
            seconds=total_seconds,
        )
