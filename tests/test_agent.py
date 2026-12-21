import json

import pytest

from belegt.agent import MAX_SEARCHES, SearchAgent
from belegt.agent.agent import PLAN, PROMPT_CHARS, Search, merge
from belegt.answer.answerer import NOT_FOUND
from belegt.contract import Hit, Passage
from belegt.evals.__main__ import main
from belegt.evals.scorer import EvalRun
from belegt.models import ModelUnavailable, PaidModelBlocked, TokenUsage

TITLES = {"bank": "Bankgesetz", "daten": "Datengesetz"}
REPORT = "Eine Bank meldet einen schweren Vorfall innerhalb von vier Stunden an die Aufsicht."
DATA = "Wer Daten verliert, meldet das innerhalb von 72 Stunden an die Datenschutzbehörde."


def hit(doc_id: str, number: int, text: str) -> Hit:
    passage = Passage(
        id=f"{doc_id}:{number}",
        doc_id=doc_id,
        section=f"Art. {number}",
        heading="Meldung",
        text=text,
    )
    return Hit(passage=passage, score=1)


class Laws:
    """Finds the bank passage for every search, and the data passage only within that law."""

    def __init__(self, extra: int = 0, length: int = 0):
        self.calls: list[tuple[str, list[str] | None]] = []
        filler = [hit("bank", n, f"Fülltext {n}. " + "x" * length) for n in range(2, 2 + extra)]
        self.bank = [hit("bank", 1, REPORT), *filler]
        self.data = [hit("daten", 1, DATA)]

    def search(self, question, k=5, doc_ids=None):
        self.calls.append((question, None if doc_ids is None else list(doc_ids)))
        found = self.data if doc_ids == ["daten"] else self.bank
        return found[:k]


class Model:
    """Plans and answers with the prepared replies, and remembers every prompt."""

    name = "fake"

    def __init__(self, plans, answers):
        self.plans, self.answers = list(plans), list(answers)
        self.plan_prompts: list[str] = []
        self.answer_prompts: list[str] = []
        self.last_usage = TokenUsage(input_tokens=10, output_tokens=2)

    def complete_json(self, system, user, schema):
        if system == PLAN:
            self.plan_prompts.append(user)
            return self.plans.pop(0)
        self.answer_prompts.append(user)
        return self.answers.pop(0)


def plan(*searches: tuple[str, str]) -> dict:
    return {"searches": [{"law": law, "search": search} for law, search in searches]}


BOTH = {
    "status": "answered",
    "answer": "Die Aufsicht in vier Stunden, die Datenschutzbehörde in 72 Stunden.",
    "quotes": [
        {"passage": 1, "quote": "meldet einen schweren Vorfall innerhalb von vier Stunden"},
        {"passage": 2, "quote": "meldet das innerhalb von 72 Stunden an die Datenschutzbehörde"},
    ],
}
BANK_ONLY = {
    "status": "answered",
    "answer": "Innerhalb von vier Stunden.",
    "quotes": [BOTH["quotes"][0]],
}
QUESTION = "Wir sind eine Bank und haben Kundendaten verloren. Wem melden wir was?"


def ask(model, laws=None, max_searches=MAX_SEARCHES, doc_ids=None):
    agent = SearchAgent(laws or Laws(), lambda name: model, TITLES, max_searches=max_searches)
    return agent, agent.ask(QUESTION, doc_ids=doc_ids)


def test_a_search_in_the_other_law_finds_what_the_first_missed():
    laws = Laws()
    model = Model([plan(("daten", "Datenverlust melden"))], [BOTH])
    agent, answer = ask(model, laws)
    assert laws.calls == [(QUESTION, None), ("Datenverlust melden", ["daten"])]
    assert answer.status == "answered"
    assert [c.doc_id for c in answer.citations] == ["bank", "daten"]
    assert agent.last_searches == [
        Search(query=QUESTION),
        Search(query="Datenverlust melden", law="daten"),
    ]


def test_it_stops_at_four_searches_however_many_the_model_asks_for():
    laws = Laws()
    model = Model([plan(*[("daten" if n % 2 else "bank", f"Suche {n}") for n in range(9)])], [BOTH])
    agent, answer = ask(model, laws)
    assert len(laws.calls) == MAX_SEARCHES
    assert len(model.plan_prompts) == 1 and len(model.answer_prompts) == 1
    assert answer.status == "answered"
    assert agent.last_trace is not None and agent.last_trace.searches == MAX_SEARCHES


def test_the_same_search_twice_is_made_once():
    laws = Laws()
    model = Model([plan(("bank", "Meldung"), ("bank", " Meldung "))], [BANK_ONLY])
    ask(model, laws)
    assert laws.calls == [(QUESTION, None), ("Meldung", ["bank"])]


@pytest.mark.parametrize(
    "reply", [{"weiter": "ja"}, {"searches": "alle"}, plan(("daten", "   ")), plan(("steuer", "x"))]
)
def test_a_plan_in_the_wrong_shape_or_without_a_known_law_means_search_one_alone(reply):
    laws = Laws()
    model = Model([reply], [BANK_ONLY])
    _, answer = ask(model, laws)
    assert laws.calls == [(QUESTION, None)]
    assert answer.status == "answered" and [c.doc_id for c in answer.citations] == ["bank"]


def test_one_search_asks_the_model_nothing_but_the_answer():
    laws = Laws(extra=3)
    model = Model([], [BANK_ONLY])
    agent, _ = ask(model, laws, max_searches=1)
    assert laws.calls == [(QUESTION, None)] and model.plan_prompts == []
    assert agent.last_trace is not None and agent.last_trace.searches == 1


def test_a_law_outside_the_ones_allowed_is_not_searched():
    laws = Laws()
    model = Model([plan(("daten", "Datenverlust melden"))], [BANK_ONLY])
    ask(model, laws, doc_ids=["bank"])
    assert laws.calls == [(QUESTION, ["bank"])]
    assert '"law": "bank"' in model.plan_prompts[0] and '"daten"' not in model.plan_prompts[0]


@pytest.mark.parametrize("doc_ids", [[], ["steuer"]])
def test_with_no_law_it_may_name_there_is_no_plan(doc_ids):
    laws = Laws()
    model = Model([], [BANK_ONLY])
    ask(model, laws, doc_ids=doc_ids)
    assert model.plan_prompts == [] and laws.calls == [(QUESTION, doc_ids)]


def test_the_planner_gets_the_question_and_the_laws_and_nothing_from_the_documents():
    model = Model([plan()], [BANK_ONLY])
    ask(model)
    prompt = model.plan_prompts[0]
    assert prompt.endswith(f"Frage: {QUESTION}") and '"title": "Datengesetz"' in prompt
    assert "vier Stunden" not in prompt


def test_the_passages_always_fit_into_one_prompt_and_every_search_gets_its_share():
    laws = Laws(extra=40, length=1900)  # many passages close to the longest there are
    model = Model([plan(("daten", "Datenverlust melden"))], [BOTH])
    ask(model, laws)
    prompt = model.answer_prompts[0]
    passages = json.loads(prompt.split("\n\nFrage:")[0].removeprefix("Textstellen:\n"))
    assert len(prompt) <= PROMPT_CHARS
    assert 2 < len(passages) < 10
    # Search two's best passage comes right after search one's best, not after all of search one.
    assert [p["source"] for p in passages[:2]] == ["Bankgesetz, Art. 1", "Datengesetz, Art. 1"]


def test_merge_takes_the_best_of_each_search_first_and_each_passage_once():
    a = [hit("bank", 1, REPORT), hit("bank", 2, "B"), hit("bank", 3, "C")]
    b = [hit("daten", 1, DATA), hit("bank", 2, "B")]
    assert [h.passage.id for h in merge([a, b])] == ["bank:1", "daten:1", "bank:2", "bank:3"]


def test_a_made_up_quote_still_means_no_answer():
    made_up = {
        "status": "answered",
        "answer": "Sofort.",
        "quotes": [{"passage": 1, "quote": "meldet jeden Vorfall sofort an die Aufsicht"}],
    }
    model = Model([plan()], [made_up, made_up])
    _, answer = ask(model)
    assert (answer.status, answer.text, answer.citations) == ("not_found", NOT_FOUND, [])


def test_planning_counts_as_model_time_and_tokens():
    model = Model([plan(("daten", "Datenverlust melden"))], [BOTH])
    agent, _ = ask(model)
    trace = agent.last_trace
    assert trace is not None
    # One plan and one answer, each 10 tokens in and 2 out.
    assert (trace.tokens_in, trace.tokens_out, trace.tries, trace.searches) == (20, 4, 1, 2)


@pytest.mark.parametrize("stage", ["plan", "search", "answer"])
def test_failed_agent_calls_report_only_attempted_work(stage, monkeypatch):
    now = 0.0
    monkeypatch.setattr("time.perf_counter", lambda: now)

    def spend(step):
        nonlocal now
        now += 1
        if stage == step:
            raise ModelUnavailable("private server address", "timeout")

    class TimedModel(Model):
        def complete_json(self, system, user, schema):
            spend("plan" if system == PLAN else "answer")
            return super().complete_json(system, user, schema)

    class TimedSearch(Laws):
        def search(self, question, k=5, doc_ids=None):
            spend("search")
            return super().search(question, k, doc_ids)

    entries = []
    model = TimedModel([plan(("daten", "Datenverlust melden"))], [])
    agent = SearchAgent(TimedSearch(), lambda name: model, TITLES, on_trace=entries.append)
    with pytest.raises(ModelUnavailable, match="private server address"):
        agent.ask(QUESTION)

    [entry] = entries
    assert agent.last_trace == entry
    assert (entry.status, entry.error) == ("error", "timeout")
    assert (
        entry.searches == len(agent.last_searches) == {"plan": 0, "search": 1, "answer": 2}[stage]
    )
    assert entry.search_seconds == entry.searches
    assert entry.model_seconds == (2 if stage == "answer" else 1)
    assert entry.total_seconds == entry.model_seconds + entry.search_seconds
    assert "private server address" not in entry.model_dump_json()
    assert QUESTION not in entry.model_dump_json()


def test_a_blocked_model_fails_before_any_search():
    laws = Laws()

    def blocked(name):
        raise PaidModelBlocked("paid")

    with pytest.raises(PaidModelBlocked):
        SearchAgent(laws, blocked, TITLES).ask(QUESTION, model="expensive")
    assert laws.calls == []


def test_more_than_four_searches_is_refused():
    with pytest.raises(ValueError):
        SearchAgent(Laws(), lambda name: Model([], []), TITLES, max_searches=MAX_SEARCHES + 1)


def test_the_eval_loads_the_question_file_it_is_given(tmp_path):
    # No model and no database: the word-matching baseline on the two-law questions.
    assert main(["eu-recht", "--questions", "multi_law.jsonl", "--results-dir", str(tmp_path)]) == 0
    [file] = tmp_path.glob("*.json")
    run = EvalRun.model_validate_json(file.read_text(encoding="utf-8"))
    assert run.questions_file == "multi_law.jsonl"
    assert {r.kind for r in run.results} == {"multi_law"} and len(run.results) == 5


def test_the_agent_needs_a_model(capsys):
    with pytest.raises(SystemExit):
        main(["eu-recht", "--searches", "4"])
    assert "--searches needs --model" in capsys.readouterr().err
