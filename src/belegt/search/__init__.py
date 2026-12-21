"""Find the passages that answer a question, in Postgres.

Two searches read the same table: by meaning (pgvector, the distance between embeddings) and by
words (Postgres full text with German word stems). "both" merges the two lists by rank.

    uv run python -m belegt.search index eu-recht
"""

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from typing import Literal

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.types.json import Jsonb

from ..contract import EmbedModel, Hit, Passage

Fingerprint = tuple[str, dict]  # the md5 of the body, and the passage without its text

Mode = Literal["meaning", "words", "both"]
MODES: tuple[Mode, ...] = ("meaning", "words", "both")
DEFAULT_MODE: Mode = "meaning"  # the best on the dev questions: the runs are in evals/results/
DEFAULT_URL = "postgresql://belegt:belegt@localhost:5433/belegt"  # compose.yml

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS passages (
    pack text NOT NULL,
    id text NOT NULL,
    doc_id text NOT NULL,
    passage jsonb NOT NULL,  -- the Passage from contract.py, given back as it is
    body text NOT NULL,      -- what both searches read: title, place, heading and text
    words tsvector GENERATED ALWAYS AS (to_tsvector('german', body)) STORED,
    PRIMARY KEY (pack, id)
);
CREATE INDEX IF NOT EXISTS passages_words ON passages USING gin (words);
CREATE TABLE IF NOT EXISTS embeddings (
    pack text NOT NULL,
    passage_id text NOT NULL,
    model text NOT NULL,     -- the name in models.toml: the index knows which model made it
    body_md5 text NOT NULL,  -- of the body that was embedded, so unchanged ones are skipped
    embedding vector NOT NULL,
    PRIMARY KEY (pack, passage_id, model),
    FOREIGN KEY (pack, passage_id) REFERENCES passages (pack, id) ON DELETE CASCADE
);
"""


class SearchError(Exception):
    """Something to start or to run first. The message says what."""


def connect(url: str | None = None) -> psycopg.Connection:
    url = url or os.environ.get("DATABASE_URL", DEFAULT_URL)
    try:
        return psycopg.connect(url, autocommit=True, connect_timeout=5)
    except psycopg.OperationalError as error:
        where = conninfo_to_dict(url)
        place = f"{where.get('host', 'localhost')}:{where.get('port', 5432)}"
        raise SearchError(
            f"No database answers at {place}. Start it with: docker compose up -d db"
        ) from error


def body(passage: Passage, title: str) -> str:
    """The law's title and where the passage is, then its text: "DORA … Art. 19 Abs. 1 …"."""
    where = " ".join(x for x in (passage.section, passage.point) if x)
    head = f"{where} – {passage.heading}" if passage.heading else where
    return f"{title}\n{head}\n{passage.text}"


def fingerprints(passages: Sequence[Passage], titles: Mapping[str, str]) -> dict[str, Fingerprint]:
    """What the index must hold for these passages: what was embedded, and what is shown."""
    return {
        p.id: (
            hashlib.md5(body(p, titles[p.doc_id]).encode()).hexdigest(),
            p.model_dump(exclude={"text"}),
        )
        for p in passages
    }


def index(
    conn: psycopg.Connection,
    pack: str,
    passages: Sequence[Passage],
    titles: dict[str, str],
    model: EmbedModel,
    batch: int = 32,
) -> int:
    """Put a pack into the database. Run again, it changes only what changed.

    Returns how many passages it embedded.
    """
    with conn.transaction():
        conn.execute(SCHEMA)
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO passages (pack, id, doc_id, passage, body)
                   VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (pack, id) DO UPDATE SET doc_id = EXCLUDED.doc_id,
                       passage = EXCLUDED.passage, body = EXCLUDED.body""",
                [
                    (pack, p.id, p.doc_id, Jsonb(p.model_dump()), body(p, titles[p.doc_id]))
                    for p in passages
                ],
            )
        conn.execute(
            "DELETE FROM passages WHERE pack = %s AND NOT id = ANY(%s)",
            (pack, [p.id for p in passages]),
        )
        # Same name, different size: the model behind the name changed, so start again.
        conn.execute(
            """DELETE FROM embeddings
               WHERE pack = %s AND model = %s AND vector_dims(embedding) <> %s""",
            (pack, model.name, model.dim),
        )
    todo = conn.execute(
        """SELECT p.id, p.body FROM passages p
           LEFT JOIN embeddings e
               ON e.pack = p.pack AND e.passage_id = p.id AND e.model = %s
           WHERE p.pack = %s AND e.body_md5 IS DISTINCT FROM md5(p.body)
           ORDER BY p.id""",
        (model.name, pack),
    ).fetchall()
    for start in range(0, len(todo), batch):
        chunk = todo[start : start + batch]
        vectors = model.embed_documents([text for _, text in chunk])
        with conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO embeddings (pack, passage_id, model, body_md5, embedding)
                   VALUES (%s, %s, %s, md5(%s), %s::vector)
                   ON CONFLICT (pack, passage_id, model) DO UPDATE
                   SET body_md5 = EXCLUDED.body_md5, embedding = EXCLUDED.embedding""",
                [
                    (pack, pid, model.name, text, _vector(v))
                    for (pid, text), v in zip(chunk, vectors, strict=True)
                ],
            )
    return len(todo)


def fuse(lists: Sequence[Sequence[Hit]], k: int, c: int = 60) -> list[Hit]:
    """Merge ranked lists by rank, not by score: on each list, place n is worth 1 / (c + n)."""
    score: dict[str, float] = {}
    passage: dict[str, Passage] = {}
    for hits in lists:
        for place, hit in enumerate(hits, 1):
            score[hit.passage.id] = score.get(hit.passage.id, 0.0) + 1 / (c + place)
            passage.setdefault(hit.passage.id, hit.passage)
    best = sorted(score, key=lambda pid: (-score[pid], pid))[:k]
    return [Hit(passage=passage[pid], score=score[pid]) for pid in best]


class PgSearcher:
    """A Searcher (see contract.py) over one pack. It connects at the first question."""

    def __init__(
        self,
        pack: str,
        model: EmbedModel | None,
        mode: Mode = "meaning",
        url: str | None = None,
        depth: int = 50,  # how far down each list "both" looks before merging
        expected: Mapping[str, Fingerprint] | None = None,  # from fingerprints(); None: no check
    ):
        if mode != "words" and model is None:
            raise ValueError(f"searching by {mode} needs an embedding model")
        self.name = f"pg-{mode}"
        self._pack = pack
        self._model = model
        self._mode = mode
        self._url = url
        self._depth = depth
        self._expected = expected
        self._conn: psycopg.Connection | None = None

    def search(self, question: str, k: int = 5, doc_ids: Sequence[str] | None = None) -> list[Hit]:
        if self._conn is None or self._conn.closed:
            conn = connect(self._url)
            self._check(conn)
            self._conn = conn
        docs = list(doc_ids) if doc_ids is not None else None
        if self._mode == "words":
            return self._words(self._conn, question, k, docs)
        if self._mode == "meaning":
            return self._meaning(self._conn, question, k, docs)
        depth = max(k, self._depth)
        lists = [self._meaning(self._conn, question, depth, docs)]
        lists.append(self._words(self._conn, question, depth, docs))
        return fuse(lists, k)

    def _check(self, conn: psycopg.Connection) -> None:
        """Refuse an index that would give bad results without saying so."""
        run = f"uv run python -m belegt.search index {self._pack}"
        try:
            count = conn.execute(
                "SELECT count(*) FROM passages WHERE pack = %s", (self._pack,)
            ).fetchone()
        except psycopg.errors.UndefinedTable as error:
            raise SearchError(f"The database has no index yet. Run: {run}") from error
        if not count or not count[0]:
            raise SearchError(f"The index has no passages of {self._pack}. Run: {run}")
        if self._expected is not None:
            self._check_passages(conn, run)
        if self._model is None:
            return
        made = {
            name: (n, dims)
            for name, n, dims in conn.execute(
                # Only embeddings of the body as it is now count: a run that stopped halfway
                # leaves new bodies with old embeddings.
                """SELECT e.model, count(*) FILTER (WHERE e.body_md5 = md5(p.body)),
                          max(vector_dims(e.embedding))
                   FROM embeddings e JOIN passages p ON p.pack = e.pack AND p.id = e.passage_id
                   WHERE e.pack = %s GROUP BY e.model ORDER BY e.model""",
                (self._pack,),
            ).fetchall()
        }
        name = self._model.name
        if name not in made:
            others = ", ".join(made) or "no embedding model"
            raise SearchError(
                f"The {self._pack} index was made with {others}, not {name}. "
                f"Run: {run} --embed {name}"
            )
        if made[name] != (count[0], self._model.dim):
            raise SearchError(
                f"The {self._pack} index for {name} is not complete or has the wrong size. "
                f"Run: {run} --embed {name}"
            )

    def _check_passages(self, conn: psycopg.Connection, run: str) -> None:
        """Refuse an index filled before the passages changed: it would find old text."""
        assert self._expected is not None
        stored = {
            pid: (md5, rest)
            for pid, md5, rest in conn.execute(
                "SELECT id, md5(body), passage - 'text' FROM passages WHERE pack = %s",
                (self._pack,),
            ).fetchall()
        }
        changed = sum(1 for pid, f in self._expected.items() if pid in stored and stored[pid] != f)
        gone = len(stored.keys() - self._expected.keys())
        new = len(self._expected.keys() - stored.keys())
        if changed or gone or new:
            raise SearchError(
                f"The {self._pack} index does not match the passages: {changed} changed, "
                f"{gone} gone, {new} new. Run: {run}"
            )

    def _meaning(
        self, conn: psycopg.Connection, question: str, k: int, docs: list[str] | None
    ) -> list[Hit]:
        assert self._model is not None
        vector = _vector(self._model.embed_query(question))
        rows = conn.execute(
            """SELECT p.passage, 1 - (e.embedding <=> %(q)s::vector)
               FROM embeddings e JOIN passages p ON p.pack = e.pack AND p.id = e.passage_id
               WHERE e.pack = %(pack)s AND e.model = %(model)s
                 AND (%(docs)s::text[] IS NULL OR p.doc_id = ANY(%(docs)s))
               ORDER BY e.embedding <=> %(q)s::vector, p.id
               LIMIT %(k)s""",
            {"q": vector, "pack": self._pack, "model": self._model.name, "docs": docs, "k": k},
        ).fetchall()
        return [Hit(passage=Passage.model_validate(p), score=s) for p, s in rows]

    def _words(
        self, conn: psycopg.Connection, question: str, k: int, docs: list[str] | None
    ) -> list[Hit]:
        # Any word may match ("a or b"): if all had to, a long question would find nothing.
        # websearch_to_tsquery drops German stop words, stems the rest and never fails to parse.
        words = " or ".join(re.findall(r"\w+", question))
        rows = conn.execute(
            """SELECT p.passage, ts_rank(p.words, q) AS score
               FROM passages p, websearch_to_tsquery('german', %(words)s) AS q
               WHERE p.pack = %(pack)s AND p.words @@ q
                 AND (%(docs)s::text[] IS NULL OR p.doc_id = ANY(%(docs)s))
               ORDER BY score DESC, p.id
               LIMIT %(k)s""",
            {"words": words, "pack": self._pack, "docs": docs, "k": k},
        ).fetchall()
        return [Hit(passage=Passage.model_validate(p), score=s) for p, s in rows]


def _vector(values: Sequence[float]) -> str:
    """pgvector reads a vector as text: '[0.1,0.2]'. So no extra package is needed for it."""
    return "[" + ",".join(str(float(x)) for x in values) + "]"
