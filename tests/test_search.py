import math
import re
import socket
import uuid

import pytest

from belegt.api import app
from belegt.contract import Hit, Passage
from belegt.evals.__main__ import main as evals_main
from belegt.mcp.__main__ import searcher_for
from belegt.models import ModelRegistry
from belegt.packs import load_pack, read_passages
from belegt.search import (
    SCHEMA,
    PgSearcher,
    SearchError,
    body,
    connect,
    fingerprints,
    fuse,
    index,
)
from belegt.search.__main__ import main as search_main

TITLES = {"muster": "Muster-Richtlinie (EU) 0000/1", "dora": "DORA, Verordnung (EU) 0000/2"}


def sample() -> list[Passage]:
    def p(id_, doc, section, text, point="", heading=""):
        return Passage(id=id_, doc_id=doc, section=section, point=point, heading=heading, text=text)

    return [
        p("muster:art23:4.a", "muster", "Art. 23", "(4) Ein erheblicher Sicherheitsvorfall ist "
          "innerhalb von 24 Stunden zu melden.", "Abs. 4 lit. a", "Berichtspflichten"),
        p("muster:art2", "muster", "Art. 2", "Im Haus dürfen Hunde und Katzen leben."),
        p("muster:art3", "muster", "Art. 3", "Fahrräder stehen im Keller, nicht im Stiegenhaus."),
        p("dora:art19", "dora", "Art. 19", "Finanzunternehmen melden schwerwiegende IKT-Vorfälle."),
        p("dora:art5", "dora", "Art. 5", "Das Leitungsorgan trägt die Verantwortung."),
    ]  # fmt: skip


class FakeEmbed:
    """One dimension per word of a short list, and one that every text has, so none is all zeros.

    It knows one word with the same meaning that the texts never use: "Hackerangriff".
    """

    WORDS = ("sicherheitsvorfall", "melden", "dora", "hunde", "fahrräder", "leitungsorgan")
    SAME = {"hackerangriff": "sicherheitsvorfall"}

    def __init__(self, name: str = "fake", dim: int = 16):
        self.name, self.dim = name, dim

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        vector[-1] = 1.0
        for word in re.findall(r"\w+", text.lower()):
            word = self.SAME.get(word, word)
            if word in self.WORDS:
                vector[self.WORDS.index(word)] += 1
        size = math.sqrt(sum(x * x for x in vector))
        return [x / size for x in vector]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)

    def embed_documents(self, texts):
        return [self._one(t) for t in texts]


def closed_url() -> str:
    with socket.socket() as s:  # a free port: nothing listens there once it is closed
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"postgresql://belegt:belegt@127.0.0.1:{port}/belegt"


def hit(pid: str) -> Hit:
    return Hit(passage=Passage(id=pid, doc_id="d", section="Art. 1", text="x"), score=0.0)


# Without Postgres or a model


def test_a_passage_on_both_lists_beats_one_on_a_single_list():
    meaning = [hit("a"), hit("b"), hit("c")]
    words = [hit("c"), hit("d")]
    assert [h.passage.id for h in fuse([meaning, words], k=3)] == ["c", "a", "b"]


def test_merging_is_stable_and_stops_at_k():
    one, two = [hit("b"), hit("a")], [hit("a"), hit("b")]
    assert [h.passage.id for h in fuse([one, two], k=5)] == ["a", "b"]  # a tie: by id
    assert len(fuse([[hit(str(n)) for n in range(9)]], k=4)) == 4


def test_the_searched_text_holds_title_place_heading_and_text():
    text = body(sample()[0], TITLES["muster"])
    assert text.split("\n")[:2] == [
        "Muster-Richtlinie (EU) 0000/1",
        "Art. 23 Abs. 4 lit. a – Berichtspflichten",
    ]
    assert text.endswith("innerhalb von 24 Stunden zu melden.")
    assert body(sample()[2], TITLES["muster"]).split("\n")[1] == "Art. 3"


def test_meaning_needs_an_embedding_model():
    with pytest.raises(ValueError, match="needs an embedding model"):
        PgSearcher("muster", None, "both")


def test_no_database_is_one_sentence_that_says_what_to_start():
    searcher = PgSearcher("muster", FakeEmbed(), "both", url=closed_url())  # no connection yet
    with pytest.raises(
        SearchError,
        match=r"^No database answers at 127\.0\.0\.1:\d+\. Start it with: docker compose up -d db$",
    ):  # noqa: E501
        searcher.search("Was gilt?")


def test_the_commands_print_that_sentence_too(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DATABASE_URL", closed_url())
    assert search_main(["find", "eu-recht", "Was gilt?", "--mode", "words"]) == 1
    assert evals_main(["eu-recht", "--search", "words", "--results-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert err.count("Start it with: docker compose up -d db") == 2
    assert not list(tmp_path.iterdir())


def test_every_entry_point_checks_the_index_against_the_passages_it_loaded(monkeypatch, tmp_path):
    eu = load_pack("eu-recht")
    want = fingerprints(read_passages(eu), {d.id: d.title for d in eu.documents})
    seen = []

    class Recorder:  # stands in for PgSearcher, so no database is needed
        name = "pg-words"

        def __init__(self, pack, model, mode="meaning", **kwargs):
            seen.append(kwargs.get("expected"))

        def search(self, question, k=5, doc_ids=None):
            return []

    for module in ("api", "mcp.__main__", "evals.__main__", "search.__main__"):
        monkeypatch.setattr(f"belegt.{module}.PgSearcher", Recorder)
    monkeypatch.setenv("BELEGT_PACK", "eu-recht")
    app()
    searcher_for(eu, read_passages(eu))
    assert search_main(["find", "eu-recht", "Was gilt?", "--mode", "words"]) == 0
    assert evals_main(["eu-recht", "--search", "words", "--results-dir", str(tmp_path)]) == 0
    assert len(seen) == 4 and all(expected == want for expected in seen)


# With Postgres (docker compose up -d db). The fake model stands in for Ollama.


@pytest.fixture
def db():
    conn = connect()
    conn.execute(SCHEMA)  # so a test run alone on a new database finds the tables
    pack = f"test-{uuid.uuid4().hex[:8]}"
    yield conn, pack
    conn.execute("DELETE FROM passages WHERE pack = %s", (pack,))
    conn.close()


def ids(hits: list[Hit]) -> list[str]:
    return [h.passage.id for h in hits]


def count(conn, table: str, pack: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table} WHERE pack = %s", (pack,)).fetchone()[0]


@pytest.mark.live
def test_filling_the_index_twice_doubles_nothing(db):
    conn, pack = db
    assert index(conn, pack, sample(), TITLES, FakeEmbed()) == 5
    assert index(conn, pack, sample(), TITLES, FakeEmbed()) == 0
    assert (count(conn, "passages", pack), count(conn, "embeddings", pack)) == (5, 5)


@pytest.mark.live
def test_a_changed_passage_is_embedded_again_and_a_removed_one_is_gone(db):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed())
    changed = sample()[:4]
    changed[0] = changed[0].model_copy(update={"text": "(4) Ein Sicherheitsvorfall ist zu melden."})
    assert index(conn, pack, changed, TITLES, FakeEmbed()) == 1
    assert (count(conn, "passages", pack), count(conn, "embeddings", pack)) == (4, 4)
    [first] = PgSearcher(pack, FakeEmbed(), "words").search("Sicherheitsvorfall", k=1)
    assert first.passage == changed[0]


@pytest.mark.live
def test_words_find_section_numbers_names_and_other_word_forms(db):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed())
    words = PgSearcher(pack, None, "words")
    assert ids(words.search("Was steht in Art. 23?"))[0] == "muster:art23:4.a"
    assert {h.passage.doc_id for h in words.search("Was verlangt DORA?")} == {"dora"}
    assert ids(words.search("Darf ich einen Hund halten?")) == ["muster:art2"]  # text: "Hunde"


@pytest.mark.live
def test_meaning_finds_what_the_words_miss(db):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed())
    assert PgSearcher(pack, None, "words").search("Hackerangriff?") == []
    assert ids(PgSearcher(pack, FakeEmbed(), "meaning").search("Hackerangriff?"))[0] == (
        "muster:art23:4.a"
    )
    both = ids(PgSearcher(pack, FakeEmbed(), "both").search("Hackerangriff bei DORA?", k=3))
    assert "muster:art23:4.a" in both and {"dora:art19", "dora:art5"} & set(both)


@pytest.mark.live
@pytest.mark.parametrize("mode", ["meaning", "words", "both"])
def test_doc_ids_limit_the_search_inside_the_database(db, mode):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed())
    found = PgSearcher(pack, FakeEmbed(), mode).search("Wer muss melden?", k=2, doc_ids=["dora"])
    assert {h.passage.doc_id for h in found} == {"dora"}
    if mode != "words":  # the best two overall are not both from dora, so a later filter left one
        assert len(found) == 2


@pytest.mark.live
def test_another_embedding_model_is_a_clear_error_and_two_can_live_side_by_side(db):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed("fake-a"))
    with pytest.raises(SearchError, match=f"{pack} index was made with fake-a, not fake-b"):
        PgSearcher(pack, FakeEmbed("fake-b"), "meaning").search("Was gilt?")
    index(conn, pack, sample(), TITLES, FakeEmbed("fake-b", dim=12))
    for name, dim in (("fake-a", 16), ("fake-b", 12)):
        assert len(PgSearcher(pack, FakeEmbed(name, dim), "meaning").search("Was gilt?")) == 5
    with pytest.raises(SearchError, match="wrong size"):
        PgSearcher(pack, FakeEmbed("fake-b", dim=20), "meaning").search("Was gilt?")


@pytest.mark.live
def test_an_unknown_or_incomplete_index_is_refused(db):
    conn, pack = db
    with pytest.raises(SearchError, match=f"no passages of {pack}. Run: uv run python -m belegt"):
        PgSearcher(pack, None, "words").search("Was gilt?")
    index(conn, pack, sample(), TITLES, FakeEmbed())
    conn.execute("DELETE FROM embeddings WHERE pack = %s AND passage_id = 'dora:art5'", (pack,))
    with pytest.raises(SearchError, match="not complete"):
        PgSearcher(pack, FakeEmbed(), "meaning").search("Was gilt?")


@pytest.mark.live
def test_an_index_older_than_the_passages_is_refused(db):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed())

    def search(passages, titles=TITLES):
        expected = fingerprints(passages, titles)
        return PgSearcher(pack, None, "words", expected=expected).search("melden")

    assert ids(search(sample()))  # the same passages as in the index: it searches
    changed, paged = sample(), sample()
    changed[0] = changed[0].model_copy(update={"text": "(4) Binnen 12 Stunden zu melden."})
    paged[3] = paged[3].model_copy(update={"page_start": 7})  # the same text on another page
    extra = Passage(id="dora:art6", doc_id="dora", section="Art. 6", text="Ein Rahmen.")
    for passages, counts in [
        (changed, "1 changed, 0 gone, 0 new"),
        (paged, "1 changed, 0 gone, 0 new"),
        (sample()[:-1], "0 changed, 1 gone, 0 new"),
        ([*sample(), extra], "0 changed, 0 gone, 1 new"),
        ([], "0 changed, 5 gone, 0 new"),  # expecting none is a check too, not "don't check"
    ]:
        with pytest.raises(SearchError, match=rf"match the passages: {counts}\. Run: uv run"):
            search(passages)
    renamed = {**TITLES, "dora": "DORA, Verordnung (EU) 2022/2554"}  # the title is embedded too
    with pytest.raises(SearchError, match="2 changed, 0 gone, 0 new"):
        search(sample(), renamed)


@pytest.mark.live
def test_an_index_run_that_stopped_halfway_is_refused(db):
    conn, pack = db
    index(conn, pack, sample(), TITLES, FakeEmbed())
    # As if the passages were written and the program stopped before embedding the new text.
    conn.execute(
        "UPDATE passages SET body = body || ' Neu.' WHERE pack = %s AND id = 'dora:art5'", (pack,)
    )
    with pytest.raises(SearchError, match="not complete"):
        PgSearcher(pack, FakeEmbed(), "meaning").search("Was gilt?")
    index(conn, pack, sample(), TITLES, FakeEmbed())  # filling it again repairs it
    assert len(PgSearcher(pack, FakeEmbed(), "meaning").search("Was gilt?")) == 5


@pytest.mark.live
def test_the_real_embedding_model_finds_a_hacker_attack_as_a_security_incident(db):
    conn, pack = db
    model = ModelRegistry().embed()  # Ollama with the default embedding model
    index(conn, pack, sample(), TITLES, model)
    found = PgSearcher(pack, model, "meaning").search("Was muss ich nach einem Hackerangriff tun?")
    assert ids(found)[0] == "muster:art23:4.a"
