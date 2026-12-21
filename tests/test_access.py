"""Access rights: what a person may not read is never searched, shown or hinted at."""

import asyncio
import json
import sys

import pytest
from fastapi.testclient import TestClient
from mcp import Client, StdioServerParameters
from pydantic import ValidationError

from belegt.access import EVERYONE, groups_of, load_users, narrow, readable
from belegt.agent import SearchAgent
from belegt.answer import ModelAnswerer
from belegt.api import app as real_app
from belegt.api import create_app, demo
from belegt.baseline import KeywordSearcher
from belegt.contract import Passage
from belegt.mcp import create_server
from belegt.models import ModelRegistry
from belegt.packs import PACKS_DIR, Document, Pack, load_pack

QUESTION = "Wie hoch ist das Gehalt im Team Kranich?"
SECRET = "4.200 Euro"


def document(doc_id: str, title: str, groups: list[str]) -> Document:
    return Document(
        id=doc_id,
        title=title,
        publisher="Muster GmbH",
        version="1",
        splitter="headings",
        republish=True,
        groups=groups,
        path=f"{doc_id}.md",
    )


PACK = Pack(
    name="firma",
    title="Muster GmbH",
    language="de",
    disclaimer="Frei erfunden.",
    documents=[
        document("regeln", "Teamregeln", [EVERYONE]),
        document("gehalt", "Gehaltsliste", ["personal"]),
    ],
)
PASSAGES = [
    Passage(id="regeln:1:", doc_id="regeln", section="1", text="Das Team trifft sich montags."),
    Passage(
        id="gehalt:1:",
        doc_id="gehalt",
        section="1",
        text=f"Das Gehalt im Team Kranich beträgt {SECRET} im Monat.",
    ),
]
USERS = {"hr-user": ["personal"], "it-user": ["technik"]}
TITLES = {d.id: d.title for d in PACK.documents}


class Seen:
    """A searcher and a model that remember what they were given and gave back."""

    name = "fake-chat"

    def __init__(self):
        self._search = KeywordSearcher(PASSAGES)
        self.doc_ids: list = []
        self.hits: list = []
        self.prompts: list[str] = []
        self.last_usage = None

    def search(self, question, k=5, doc_ids=None):
        self.doc_ids.append(doc_ids)
        hits = self._search.search(question, k=k, doc_ids=doc_ids)
        self.hits += hits
        return hits

    def complete_json(self, system, user, schema):
        """Answers with the first passage it was shown, word for word."""
        self.prompts.append(system + user)
        shown = json.loads(user.split("Textstellen:\n", 1)[1].split("\n\nFrage:", 1)[0])
        text = shown[0]["text"]
        return {"status": "answered", "answer": text, "quotes": [{"passage": 1, "quote": text}]}


def app(seen: Seen, pack: Pack = PACK) -> TestClient:
    answerer = ModelAnswerer(seen, lambda name: seen, TITLES)
    return TestClient(create_app(pack, PASSAGES, answerer, ModelRegistry(env={}), USERS))


def ask(client: TestClient, user: str | None = None, **body) -> dict:
    headers = {"X-Belegt-User": user} if user else {}
    response = client.post("/api/ask", json={"question": QUESTION, **body}, headers=headers)
    assert response.status_code == 200
    return response.json()


def test_nothing_hidden_in_the_hits():
    seen = Seen()
    ask(app(seen))
    assert seen.hits and {h.passage.doc_id for h in seen.hits} == {"regeln"}
    seen = Seen()
    ask(app(seen), "hr-user")
    assert "gehalt" in {h.passage.doc_id for h in seen.hits}  # the same question finds it


def test_nothing_hidden_in_the_prompt():
    seen = Seen()
    ask(app(seen))
    assert seen.prompts and not any(SECRET in p or "Gehaltsliste" in p for p in seen.prompts)
    seen = Seen()
    ask(app(seen), "hr-user")
    assert SECRET in seen.prompts[0] and "Gehaltsliste" in seen.prompts[0]


def test_nothing_hidden_in_the_answer():
    assert SECRET not in ask(app(Seen()))["text"]
    assert SECRET in ask(app(Seen()), "hr-user")["text"]


def test_nothing_hidden_in_the_citations():
    citations = ask(app(Seen()))["citations"]
    assert citations and {c["doc_id"] for c in citations} == {"regeln"}
    assert {c["doc_id"] for c in ask(app(Seen()), "hr-user")["citations"]} == {"gehalt"}


def test_a_hidden_passage_is_like_one_that_does_not_exist():
    client = app(Seen())
    hidden = client.get("/api/passages/gehalt:1:")
    missing = client.get("/api/passages/nope:1:")
    assert (hidden.status_code, hidden.json()) == (missing.status_code, missing.json())
    assert hidden.status_code == 404
    shown = client.get("/api/passages/gehalt:1:", headers={"X-Belegt-User": "hr-user"})
    assert SECRET in shown.json()["text"]


def test_a_hidden_document_is_like_one_that_does_not_exist():
    client = app(Seen())
    hidden, missing = ask(client, doc_ids=["gehalt"]), ask(client, doc_ids=["nope"])
    hidden.pop("seconds"), missing.pop("seconds")
    assert hidden == missing and hidden["status"] == "not_found"
    documents = client.get("/api/pack").json()["documents"]
    assert [d["id"] for d in documents] == ["regeln"]


def test_an_unknown_name_or_another_group_reads_only_what_everyone_may():
    for user in ("someone", "it-user"):
        seen = Seen()
        answer = ask(app(seen), user)
        assert seen.doc_ids == [["regeln"]] and SECRET not in answer["text"]


def test_who_may_read_nothing_finds_nothing_and_never_everything():
    closed = PACK.model_copy(update={"documents": [document("gehalt", "Gehaltsliste", ["hr"])]})
    seen = Seen()
    answer = ask(app(seen, closed))
    assert seen.doc_ids == [[]] and answer["status"] == "not_found"  # [], because None is all
    assert narrow(None, []) == [] and narrow(["gehalt", "nope"], ["gehalt"]) == ["gehalt"]


def call(tool, groups=(EVERYONE,), **arguments):
    async def run():
        server = create_server(PACK, PASSAGES, KeywordSearcher(PASSAGES), groups)
        async with Client(server) as client:
            return await client.call_tool(tool, arguments), client.instructions

    return asyncio.run(run())


def test_nothing_hidden_in_the_mcp_tools():
    found, instructions = call("search", question=QUESTION)
    assert [h["doc_id"] for h in found.structured_content["hits"]] == ["regeln"]
    assert "Gehaltsliste" not in instructions and "gehalt" not in instructions
    everything, _ = call("search", question=QUESTION, doc_ids=[])  # [] means all you may read
    assert [h["doc_id"] for h in everything.structured_content["hits"]] == ["regeln"]

    hidden, _ = call("search", question=QUESTION, doc_ids=["gehalt"])
    missing, _ = call("search", question=QUESTION, doc_ids=["nope"])
    assert hidden.content[0].text.replace("gehalt", "nope") == missing.content[0].text
    hidden, _ = call("read_passage", id="gehalt:1:")
    missing, _ = call("read_passage", id="nope:1:")
    assert hidden.content[0].text.replace("gehalt", "nope") == missing.content[0].text

    hr = groups_of(USERS, "hr-user")
    found, instructions = call("search", groups=hr, question=QUESTION)
    assert "gehalt" in [h["doc_id"] for h in found.structured_content["hits"]]
    assert "Gehaltsliste" in instructions


def test_a_document_must_say_who_may_read_it():
    fields = document("x", "x", [EVERYONE]).model_dump(exclude={"groups"})
    with pytest.raises(ValidationError, match="groups"):
        Document(**fields)
    with pytest.raises(ValidationError, match="groups"):
        Document(**fields, groups=[])


def test_the_five_laws_stay_open_to_everybody():
    laws = load_pack("eu-recht")
    assert len(laws.documents) == 5
    assert readable(laws, groups_of(load_users(laws), None)) == [d.id for d in laws.documents]


def test_users_come_from_a_small_file(tmp_path):
    (tmp_path / "firma").mkdir()
    (tmp_path / "firma" / "users.toml").write_text('"hr-user" = ["personal"]\n', encoding="utf-8")
    assert load_users(PACK, tmp_path) == {"hr-user": ["personal"]}
    assert load_users(PACK, PACKS_DIR) == {}  # no file: nobody, so only open documents


def test_local_roles_replace_demo_examples_and_other_packs_ignore_examples(tmp_path):
    demo_pack = load_pack("demo")
    for pack in (demo_pack, PACK):
        folder = tmp_path / pack.name
        folder.mkdir()
        (folder / "users.example.toml").write_text('sample = ["verwaltung"]', encoding="utf-8")
    assert load_users(demo_pack, tmp_path) == {"sample": ["verwaltung"]}
    assert load_users(PACK, tmp_path) == {}
    (tmp_path / "demo" / "users.toml").write_text("", encoding="utf-8")
    assert load_users(demo_pack, tmp_path) == {}


def test_the_demo_has_a_closed_document_for_its_property_manager():
    client = TestClient(demo())
    manager = {"X-Belegt-User": "hausverwaltung"}
    for headers, docs, status in [
        ({}, ["hausordnung"], "not_found"),
        ({"X-Belegt-User": "mieter"}, ["hausordnung"], "not_found"),
        (manager, ["hausordnung", "verwaltung"], "answered"),
    ]:
        listed = client.get("/api/pack", headers=headers).json()["documents"]
        assert [d["id"] for d in listed] == docs
        answer = client.post(
            "/api/ask", json={"question": "Wie hoch ist die Miete?"}, headers=headers
        )
        assert answer.json()["status"] == status
    assert client.get("/api/passages/verwaltung:1:").status_code == 404
    assert "780 Euro" in client.get("/api/passages/verwaltung:1:", headers=manager).json()["text"]


def test_the_real_app_reads_the_users_file_too(monkeypatch):
    monkeypatch.setenv("BELEGT_PACK", "demo")
    monkeypatch.setattr("belegt.api.PgSearcher", lambda *a, **k: KeywordSearcher([]))
    client = TestClient(real_app())
    manager = {"X-Belegt-User": "hausverwaltung"}
    assert len(client.get("/api/pack").json()["documents"]) == 1
    assert len(client.get("/api/pack", headers=manager).json()["documents"]) == 2


def test_the_mcp_program_searches_as_the_person_it_was_started_for():
    def start(*user):
        async def run():
            program = StdioServerParameters(
                command=sys.executable, args=["-m", "belegt.mcp", "demo", *user]
            )
            async with Client(program) as client:
                found = await client.call_tool("search", {"question": "Wie hoch ist die Miete?"})
                return client.instructions, [h["doc_id"] for h in found.structured_content["hits"]]

        return asyncio.run(run())

    instructions, found = start()
    assert "verwaltung" not in instructions and found == []
    instructions, found = start("--user", "hausverwaltung")
    assert "verwaltung" in instructions and found == ["verwaltung"]


def test_multi_search_only_plans_with_readable_documents():
    class Planner(Seen):
        def complete_json(self, system, user, schema):
            if "searches" in schema["properties"]:
                self.prompts.append(user)
                return {
                    "searches": [
                        {"law": "gehalt", "search": "Gehalt"},
                        {"law": "regeln", "search": "Team"},
                    ]
                }
            return super().complete_json(system, user, schema)

    seen = Planner()
    pack = PACK.model_copy(
        update={"documents": [*PACK.documents, document("ablauf", "Ablauf", [EVERYONE])]}
    )
    titles = {d.id: d.title for d in pack.documents}
    traces = []

    def make_agent():
        return SearchAgent(seen, lambda _: seen, titles, on_trace=traces.append)

    client = TestClient(
        create_app(
            pack,
            PASSAGES,
            ModelAnswerer(seen, lambda _: seen, titles),
            ModelRegistry(env={}),
            USERS,
            agent_factory=make_agent,
        )
    )
    assert client.get("/api/pack").json()["multi_search_available"]
    body = {"question": "Wann trifft sich das Team?"}
    assert client.post("/api/ask", json=body).status_code == 200
    assert seen.doc_ids == [["regeln", "ablauf"]]
    assert not traces
    seen.prompts.clear()
    body["multi_search"] = True
    for ids in ([], ["regeln"], ["regeln", "regeln"], ["regeln", "gehalt"]):
        assert client.post("/api/ask", json={**body, "doc_ids": ids}).status_code == 409
    assert not seen.prompts
    response = client.post("/api/ask", json=body)
    assert response.json()["status"] == "answered"
    assert seen.doc_ids[1:] == [["regeln", "ablauf"], ["regeln"]]
    assert "Gehaltsliste" not in seen.prompts[0]
    assert SECRET not in str(seen.prompts) and SECRET not in response.text
    assert len(traces) == 1 and traces[0].searches == 2


def test_multi_search_requires_a_real_model_and_two_readable_documents(monkeypatch):
    manager = {"X-Belegt-User": "hausverwaltung"}
    client = TestClient(demo())
    assert not client.get("/api/pack", headers=manager).json()["multi_search_available"]
    body = {"question": QUESTION, "multi_search": True}
    assert client.post("/api/ask", headers=manager, json=body).status_code == 409
    monkeypatch.setenv("BELEGT_PACK", "demo")
    client = TestClient(real_app())
    assert not client.get("/api/pack").json()["multi_search_available"]
    assert client.get("/api/pack", headers=manager).json()["multi_search_available"]
    assert client.post("/api/ask", json=body).status_code == 409
