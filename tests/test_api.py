import pytest
from fastapi.testclient import TestClient

from belegt.api import app as real_app
from belegt.api import create_app, demo
from belegt.models import (
    ModelError,
    ModelRegistry,
    ModelUnavailable,
    PaidModelBlocked,
    UnknownModel,
)
from belegt.packs import load_pack
from belegt.search import SearchError

client = TestClient(demo())


def ask(question, **extra):
    return client.post("/api/ask", json={"question": question, **extra})


def test_an_answer_quotes_a_passage_word_for_word():
    answer = ask("Darf mein Fahrrad im Stiegenhaus stehen?").json()
    assert answer["status"] == "answered"
    citation = answer["citations"][0]
    passage = client.get(f"/api/passages/{citation['passage_id']}").json()
    assert passage["section"] == "2"
    assert citation["quote"] in passage["text"]


def test_not_found_has_no_citations():
    answer = ask("Wer bezahlt den Rauchfangkehrer?").json()
    assert (answer["status"], answer["citations"]) == ("not_found", [])


def test_doc_ids_limit_the_search():
    assert ask("Darf mein Fahrrad hier stehen?", doc_ids=["other"]).json()["status"] == "not_found"


def test_replies_name_their_charset_so_windows_powershell_reads_umlauts():
    for reply in (ask("Ist laute Arbeit am Sonntag erlaubt?"), client.get("/api/pack")):
        assert reply.headers["content-type"] == "application/json; charset=utf-8"


def test_bad_requests():
    assert ask("?").status_code == 422
    assert ask("x" * 501).status_code == 422
    assert client.get("/api/passages/nope").status_code == 404


def test_the_page_can_list_models_and_documents():
    models = client.get("/api/models").json()
    assert sum(m["default"] for m in models) == 1
    assert not any(m["paid"] for m in models)
    assert client.get("/api/pack").json()["documents"][0]["id"] == "hausordnung"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (UnknownModel, 400),
        (PaidModelBlocked, 403),
        (ModelUnavailable, 503),
        (ModelError, 503),
        (SearchError, 503),  # database off or pack not indexed
    ],
)
def test_model_problems_become_clear_errors(error, status):
    class Broken:
        def ask(self, question, model=None, doc_ids=None):
            raise error("why")

    app = create_app(load_pack("demo"), [], Broken(), ModelRegistry(env={}))
    response = TestClient(app).post("/api/ask", json={"question": "Was gilt?"})
    assert (response.status_code, response.json()["detail"]) == (status, "why")


def test_the_real_app_starts_without_a_model_running(monkeypatch):
    monkeypatch.setenv("BELEGT_PACK", "demo")
    client = TestClient(real_app())
    assert client.get("/api/health").json() == {"status": "ok"}
    body = {"question": "Darf mein Fahrrad im Stiegenhaus stehen?", "model": "nope"}
    assert client.post("/api/ask", json=body).status_code == 400
