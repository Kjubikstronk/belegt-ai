"""Tests for step tracing, privacy guarantees, and cost per right answer (#22)."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from belegt.answer import ModelAnswerer
from belegt.api import app as real_app
from belegt.baseline import KeywordSearcher, QuoteBestHit, load_text_pack
from belegt.contract import Hit, Passage
from belegt.evals import EvalRun, evaluate, load_questions, write_result
from belegt.models import ModelRegistry, ModelUnavailable, TokenUsage
from belegt.packs import load_pack
from belegt.trace import (
    TraceEntry,
    append_trace,
    format_eval_cost_report,
    format_trace_report,
    load_traces,
    load_traces_with_skipped,
    summarize_eval_run,
    summarize_traces,
)
from belegt.trace.__main__ import main as trace_main

PASSAGE_TEXT = "Betreiber melden einen erheblichen Vorfall innerhalb von 24 Stunden an die Behörde."


class _FakeSearch:
    def __init__(self, *texts: str):
        self.hits = [
            Hit(
                passage=Passage(id=f"law:{i}", doc_id="law", section=f"Art. {i}", text=t),
                score=1.0,
            )
            for i, t in enumerate(texts, 1)
        ]

    def search(self, question: str, k: int = 5, doc_ids=None) -> list[Hit]:
        return self.hits[:k]


class _FakeChat:
    name = "fake-chat"

    def __init__(self, *steps: tuple[dict, TokenUsage | None]):
        self._steps = list(steps)
        self.last_usage: TokenUsage | None = None

    def complete_json(self, system, user, schema):
        reply, usage = self._steps.pop(0)
        self.last_usage = usage
        return reply


def _reply(*quotes: tuple[int, str], answer: str = "Innerhalb von 24 Stunden.", status="answered"):
    return {
        "status": status,
        "answer": answer,
        "quotes": [{"passage": num, "quote": text} for num, text in quotes],
    }


def test_http_chat_model_records_token_usage_and_resets_when_absent(tmp_path):
    toml = (
        'default_chat = "free"\n'
        'default_embed = "emb"\n'
        "[chat.free]\n"
        'base_url = "http://local/v1"\n'
        'model = "small"\n'
        "paid = false\n"
        "[embed.emb]\n"
        'base_url = "http://local/v1"\n'
        'model = "e"\n'
        "dim = 2\n"
        "paid = false\n"
    )
    cfg = tmp_path / "models.toml"
    cfg.write_text(toml, encoding="utf-8")

    payloads = [
        {
            "choices": [{"message": {"content": '{"ok": true}'}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
        },
        {
            "choices": [{"message": {"content": '{"ok": false}'}}],
        },
    ]

    def handler(request):
        return httpx.Response(200, json=payloads.pop(0))

    chat = ModelRegistry(cfg, {}, httpx.Client(transport=httpx.MockTransport(handler))).chat()
    assert chat.complete_json("s", "u", {}) == {"ok": True}
    assert chat.last_usage == TokenUsage(input_tokens=120, output_tokens=35)

    assert chat.complete_json("s", "u", {}) == {"ok": False}
    assert chat.last_usage is None


def test_model_answerer_records_steps_tokens_tries_and_refusal_reasons():
    recorded: list[TraceEntry] = []
    chat = _FakeChat(
        (
            _reply((1, "erfundener Satz der lang genug ist")),
            TokenUsage(input_tokens=200, output_tokens=40),
        ),
        (_reply((1, PASSAGE_TEXT)), TokenUsage(input_tokens=260, output_tokens=30)),
    )
    answerer = ModelAnswerer(
        _FakeSearch(PASSAGE_TEXT),
        lambda name: chat,
        {"law": "Testgesetz"},
        on_trace=recorded.append,
    )
    answer = answerer.ask("Wie schnell muss man melden?")
    assert answer.status == "answered"
    assert len(recorded) == 1
    entry = recorded[0]
    assert entry.model == "fake-chat"
    assert entry.status == "answered"
    assert entry.tries == 2
    assert entry.refusals == ["bad_quote"]
    assert entry.tokens_in == 460
    assert entry.tokens_out == 70
    assert entry.search_seconds >= 0.0
    assert entry.model_seconds >= 0.0
    assert entry.total_seconds >= entry.search_seconds + entry.model_seconds - 0.01


@pytest.mark.parametrize(
    ("first_reply", "expected_reason"),
    [
        ({"not": "valid"}, "invalid_json"),
        (_reply((1, "völlig erfundener Text ohne Beleg")), "bad_quote"),
        (_reply((1, PASSAGE_TEXT), answer="Innerhalb von 72 Stunden."), "unproven_number"),
        (_reply(answer="Ja, das gilt."), "no_quote"),
        (_reply((1, PASSAGE_TEXT), answer="   "), "empty_answer"),
    ],
)
def test_each_refusal_reason_is_classified_without_storing_text(first_reply, expected_reason):
    recorded: list[TraceEntry] = []
    chat = _FakeChat(
        (first_reply, TokenUsage(input_tokens=100, output_tokens=20)),
        (_reply((1, PASSAGE_TEXT)), TokenUsage(input_tokens=130, output_tokens=25)),
    )
    answerer = ModelAnswerer(
        _FakeSearch(PASSAGE_TEXT),
        lambda name: chat,
        {"law": "Testgesetz"},
        on_trace=recorded.append,
    )
    answerer.ask("Wie schnell muss man melden?")
    assert recorded[0].tries == 2
    assert expected_reason in recorded[0].refusals


def test_zero_hits_and_voluntary_not_found_have_no_refusals():
    recorded: list[TraceEntry] = []
    empty_answerer = ModelAnswerer(
        _FakeSearch(), lambda name: _FakeChat(), {}, on_trace=recorded.append
    )
    empty_answerer.ask("Gibt es hier nichts?")
    assert (
        recorded[0].tries,
        recorded[0].tokens_in,
        recorded[0].tokens_out,
        recorded[0].refusals,
    ) == (
        0,
        0,
        0,
        [],
    )

    voluntary_chat = _FakeChat(
        (_reply(status="not_found", answer=""), TokenUsage(input_tokens=90, output_tokens=10))
    )
    voluntary_answerer = ModelAnswerer(
        _FakeSearch(PASSAGE_TEXT),
        lambda name: voluntary_chat,
        {"law": "Testgesetz"},
        on_trace=recorded.append,
    )
    voluntary_answerer.ask("Wie hoch ist die Gebühr?")
    assert (recorded[1].tries, recorded[1].status, recorded[1].refusals) == (1, "not_found", [])


def test_trace_never_stores_questions_answers_or_quotes(tmp_path, monkeypatch):
    # Extra fields such as question/answer must be rejected by the schema itself.
    with pytest.raises(ValidationError):
        TraceEntry(
            timestamp="2026-12-19T00:00:00Z",
            model="qwen-4b",
            status="answered",
            search_seconds=0.01,
            model_seconds=1.2,
            total_seconds=1.21,
            tokens_in=100,
            tokens_out=20,
            tries=1,
            refusals=[],
            question="secret question",  # type: ignore[call-arg]
        )

    trace_path = tmp_path / "traces.jsonl"
    q_canary = "SECRET_QUESTION_CANARY_ALPHA"
    a_canary = "SECRET_ANSWER_CANARY_BETA"
    bad_quote_canary = "SECRET_FABRICATED_QUOTE_CANARY_GAMMA"

    chat = _FakeChat(
        (
            _reply((1, bad_quote_canary), answer=a_canary),
            TokenUsage(input_tokens=150, output_tokens=30),
        ),
        (
            _reply((1, PASSAGE_TEXT), answer=f"{a_canary} innerhalb von 24 Stunden."),
            TokenUsage(input_tokens=190, output_tokens=25),
        ),
    )
    answerer = ModelAnswerer(
        _FakeSearch(PASSAGE_TEXT),
        lambda name: chat,
        {"law": "Testgesetz"},
        on_trace=lambda entry: append_trace(entry, trace_path),
    )
    answer = answerer.ask(f"{q_canary} Wie schnell melden?")
    assert answer.status == "answered"

    raw = trace_path.read_text(encoding="utf-8")
    assert q_canary not in raw
    assert a_canary not in raw
    assert bad_quote_canary not in raw
    assert PASSAGE_TEXT not in raw
    loaded = load_traces(trace_path)
    assert len(loaded) == 1
    assert loaded[0].tries == 2 and loaded[0].refusals == ["bad_quote"]

    # Verify the real API factory writes to BELEGT_TRACE_FILE without storing question or answer.
    api_trace_path = tmp_path / "api_traces.jsonl"
    monkeypatch.setenv("BELEGT_PACK", "demo")
    monkeypatch.setenv("BELEGT_TRACE_FILE", str(api_trace_path))

    def fake_ollama(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"status":"answered",'
                                f'"answer":"{a_canary} Nicht im Stiegenhaus.",'
                                '"quotes":[{"passage":1,"quote":'
                                '"Im Stiegenhaus dürfen sie nicht stehen, '
                                'weil es ein Fluchtweg ist."}]}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 210, "completion_tokens": 42},
            },
        )

    demo_passages = load_text_pack(load_pack("demo"))
    monkeypatch.setattr(
        "belegt.api.PgSearcher", lambda *args, **kwargs: KeywordSearcher(demo_passages)
    )
    monkeypatch.setattr(
        "belegt.api.ModelRegistry",
        lambda: ModelRegistry(client=httpx.Client(transport=httpx.MockTransport(fake_ollama))),
    )
    client = TestClient(real_app())
    resp = client.post(
        "/api/ask", json={"question": f"{q_canary} Darf mein Fahrrad im Stiegenhaus stehen?"}
    )
    assert resp.status_code == 200 and resp.json()["status"] == "answered"
    api_raw = api_trace_path.read_text(encoding="utf-8")
    assert q_canary not in api_raw and a_canary not in api_raw
    api_traces = load_traces(api_trace_path)
    assert len(api_traces) == 1
    assert (api_traces[0].tokens_in, api_traces[0].tokens_out, api_traces[0].tries) == (210, 42, 1)


def test_hand_worked_trace_summary_and_eval_cost_per_right_answer(tmp_path):
    entries = [
        TraceEntry(
            timestamp="2026-12-19T00:00:01Z",
            model="qwen-4b",
            status="answered",
            search_seconds=0.10,
            model_seconds=2.00,
            total_seconds=2.10,
            tokens_in=500,
            tokens_out=50,
            tries=1,
            refusals=[],
        ),
        TraceEntry(
            timestamp="2026-12-19T00:00:02Z",
            model="qwen-4b",
            status="answered",
            search_seconds=0.20,
            model_seconds=5.00,
            total_seconds=5.20,
            tokens_in=900,
            tokens_out=100,
            tries=2,
            refusals=["bad_quote"],
        ),
        TraceEntry(
            timestamp="2026-12-19T00:00:03Z",
            model="qwen-4b",
            status="not_found",
            search_seconds=0.30,
            model_seconds=4.00,
            total_seconds=4.30,
            tokens_in=700,
            tokens_out=80,
            tries=2,
            refusals=["unproven_number", "bad_quote"],
        ),
    ]
    summary = summarize_traces(entries)
    assert summary.total_answers == 3
    assert summary.answered == 2
    assert summary.not_found == 1
    assert summary.median_search_seconds == pytest.approx(0.20)
    assert summary.max_search_seconds == pytest.approx(0.30)
    assert summary.median_model_seconds == pytest.approx(4.00)
    assert summary.max_model_seconds == pytest.approx(5.00)
    assert summary.median_total_seconds == pytest.approx(4.30)
    assert summary.max_total_seconds == pytest.approx(5.20)
    assert summary.median_tokens_in == pytest.approx(700.0)
    assert summary.median_tokens_out == pytest.approx(80.0)
    assert summary.median_total_tokens == pytest.approx(780.0)
    assert summary.second_tries == 2
    assert summary.refusal_counts == {"bad_quote": 2, "unproven_number": 1}

    report = format_trace_report(summary)
    assert "0.20s" in report and "0.30s" in report
    assert "4.00s" in report and "5.00s" in report
    assert "bad_quote: 2" in report and "unproven_number: 1" in report
    assert "2 of 3" in report

    # End-to-end eval integration with traced ModelAnswerer -> write_result -> summarize_eval_run
    pack = load_pack("demo")
    passages = load_text_pack(pack)
    searcher = KeywordSearcher(passages)
    questions = load_questions("demo", "dev")
    # 4 demo dev questions: d01 (Ruhezeiten), d02 (Fahrrad), d03 (Waschküche), d04 (not_found)
    replies = [
        # d01: right on 1st try
        (
            _reply(
                (1, "Zwischen 22 und 6 Uhr gilt Nachtruhe."),
                answer="Nachtruhe gilt zwischen 22 und 6 Uhr.",
            ),
            TokenUsage(input_tokens=400, output_tokens=60),
        ),
        # d02: wrong quote on try 1, right on try 2
        (
            _reply((1, "Fahrräder dürfen überall im Stiegenhaus stehen.")),
            TokenUsage(input_tokens=300, output_tokens=30),
        ),
        (
            _reply(
                (
                    1,
                    "Fahrräder gehören in den Fahrradraum im Keller. "
                    "Im Stiegenhaus dürfen sie nicht stehen, weil es ein Fluchtweg ist.",
                ),
                answer=(
                    "Nein, sie gehören in den Fahrradraum, weil das Stiegenhaus ein Fluchtweg ist."
                ),
            ),
            TokenUsage(input_tokens=350, output_tokens=40),
        ),
        # d03: wrong answer (says not_found on answerable)
        (
            _reply(status="not_found", answer=""),
            TokenUsage(input_tokens=300, output_tokens=20),
        ),
        # d04: KeywordSearcher finds 0 hits -> model not called (0 tries, 0 tokens) -> right!
    ]
    fake_chat = _FakeChat(*replies)
    answerer = ModelAnswerer(
        searcher, lambda name: fake_chat, {d.id: d.title for d in pack.documents}
    )
    run = evaluate(
        "demo", "dev", questions, searcher, answerer, model="qwen-4b", git_commit="abc1234"
    )
    saved = write_result(run, results_dir=tmp_path)
    reloaded = EvalRun.model_validate_json(saved.read_text(encoding="utf-8"))
    assert all(r.trace is not None for r in reloaded.results)

    cost = summarize_eval_run(reloaded)
    # 3 right answers (d01, d02, d04) out of 4; total tokens = 460+330+390+320+0 = 1500
    assert cost.right_answers == 3
    assert cost.total_questions == 4
    assert cost.total_tokens == 1500
    assert cost.tokens_per_right_answer == pytest.approx(500.0)
    assert cost.seconds_per_right_answer == pytest.approx(cost.total_seconds / 3)
    assert cost.trace_summary.second_tries == 1
    assert cost.trace_summary.refusal_counts == {"bad_quote": 1}

    cost_text = format_eval_cost_report(cost, source_label=saved.name)
    assert "3 of 4" in cost_text
    assert "500" in cost_text  # 1500 / 3 = 500 tokens per right answer
    assert "€" not in cost_text  # no invented euro amounts

    # CLI works with --trace-file + --eval, and also cleanly when trace file is missing.
    trace_file = tmp_path / "traces.jsonl"
    for e in entries:
        append_trace(e, trace_file)
    assert trace_main(["--trace-file", str(trace_file), "--eval", str(saved)]) == 0
    assert trace_main(["--trace-file", str(tmp_path / "missing.jsonl"), "--eval", str(saved)]) == 0


def test_eval_cost_handles_zero_right_answers_and_untraced_baseline():
    # Existing committed baseline result file has no trace fields yet — must still work.
    baseline_files = sorted(Path("evals/results").glob("*demo_dev_baseline.json"))
    assert baseline_files
    run = EvalRun.model_validate_json(baseline_files[0].read_text(encoding="utf-8"))
    cost = summarize_eval_run(run)
    assert cost.right_answers == 4
    assert cost.total_questions == 4
    assert cost.seconds_per_right_answer is not None
    assert cost.tokens_per_right_answer is None

    # Zero right answers must not divide by zero.
    zero_run = run.model_copy(
        update={
            "results": [
                r.model_copy(
                    update={"right_source": False, "facts": False, "correct_not_found": False}
                )
                for r in run.results
            ]
        }
    )
    zero_cost = summarize_eval_run(zero_run)
    assert zero_cost.right_answers == 0
    assert zero_cost.seconds_per_right_answer is None
    assert zero_cost.tokens_per_right_answer is None
    assert "n/a" in format_eval_cost_report(zero_cost)


def test_quote_best_hit_records_zero_model_trace():
    recorded: list[TraceEntry] = []
    pack = load_pack("demo")
    passages = load_text_pack(pack)
    answerer = QuoteBestHit(
        KeywordSearcher(passages), {d.id: d.title for d in pack.documents}, on_trace=recorded.append
    )
    answerer.ask("Darf mein Fahrrad im Stiegenhaus stehen?")
    assert len(recorded) == 1
    assert (
        recorded[0].model,
        recorded[0].tries,
        recorded[0].tokens_in,
        recorded[0].tokens_out,
    ) == (
        "baseline",
        0,
        0,
        0,
    )


def test_unwritable_trace_file_does_not_break_the_answer(tmp_path, monkeypatch, caplog):
    # Point BELEGT_TRACE_FILE at an existing directory so open() raises OSError.
    monkeypatch.setenv("BELEGT_PACK", "demo")
    monkeypatch.setenv("BELEGT_TRACE_FILE", str(tmp_path))
    demo_passages = load_text_pack(load_pack("demo"))
    monkeypatch.setattr(
        "belegt.api.PgSearcher", lambda *args, **kwargs: KeywordSearcher(demo_passages)
    )

    def fake_ollama(request):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"status":"answered",'
                                '"answer":"Im Stiegenhaus dürfen Fahrräder nicht stehen.",'
                                '"quotes":[{"passage":1,"quote":'
                                '"Im Stiegenhaus dürfen sie nicht stehen, '
                                'weil es ein Fluchtweg ist."}]}'
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )

    monkeypatch.setattr(
        "belegt.api.ModelRegistry",
        lambda: ModelRegistry(client=httpx.Client(transport=httpx.MockTransport(fake_ollama))),
    )
    client = TestClient(real_app(), raise_server_exceptions=False)
    with caplog.at_level("WARNING"):
        resp = client.post(
            "/api/ask",
            json={"question": "SECRET_TRACE_ERR_CANARY Darf mein Fahrrad im Stiegenhaus stehen?"},
        )
    assert resp.status_code == 200
    assert resp.json()["status"] == "answered"
    assert any("Could not write trace entry" in r.message for r in caplog.records)
    assert all("SECRET_TRACE_ERR_CANARY" not in r.message for r in caplog.records)


def test_half_written_trace_line_is_skipped_and_reported(tmp_path, capsys):
    trace_path = tmp_path / "traces.jsonl"
    append_trace(
        TraceEntry(
            timestamp="2026-12-19T00:00:01Z",
            model="qwen-4b",
            status="answered",
            search_seconds=0.1,
            model_seconds=2.0,
            total_seconds=2.1,
            tokens_in=400,
            tokens_out=50,
            tries=1,
            refusals=[],
        ),
        trace_path,
    )
    with trace_path.open("a", encoding="utf-8") as f:
        f.write('{"timestamp":"2026-12-19T02:00:00Z","model":"qw\n')

    entries, skipped = load_traces_with_skipped(trace_path)
    assert len(entries) == 1 and skipped == 1
    assert len(load_traces(trace_path)) == 1

    rc = trace_main(["--trace-file", str(trace_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "answers=1" in out
    assert "1 unreadable line" in out
    assert "facts in answer or quotes" in out


class _Down:
    """Works for the replies it was given, then the server is gone."""

    name = "fake-chat"

    def __init__(self, *replies: dict):
        self.replies = list(replies)
        self.last_usage: TokenUsage | None = None

    def complete_json(self, system, user, schema):
        if not self.replies:
            raise ModelUnavailable(
                "fake-chat at http://intranet.example/v1: no answer in time", "timeout"
            )
        self.last_usage = TokenUsage(input_tokens=200, output_tokens=40)
        return self.replies.pop(0)


def test_a_failed_model_call_leaves_a_trace_line_with_only_a_code(tmp_path, capsys):
    trace_path = tmp_path / "traces.jsonl"
    secret = "Projekt Kranich"
    answerer = ModelAnswerer(
        _FakeSearch(PASSAGE_TEXT),
        lambda name: _Down(_reply((1, "erfundener Satz der lang genug ist"))),
        {"law": "Law"},
        on_trace=lambda entry: append_trace(entry, trace_path),
    )
    with pytest.raises(ModelUnavailable):  # the caller still sees the error
        answerer.ask(f"{secret}: Wie schnell melden?")

    [entry] = load_traces(trace_path)
    assert (entry.status, entry.error, entry.tries, entry.refusals) == (
        "error",
        "timeout",
        2,
        ["bad_quote"],
    )
    assert (entry.tokens_in, entry.tokens_out) == (200, 40)  # the try that worked
    line = trace_path.read_text(encoding="utf-8")
    assert secret not in line and "intranet" not in line and "no answer" not in line

    assert trace_main(["--trace-file", str(trace_path), "--eval", str(_no_eval(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "error=1" in out and "failed model calls     1 of 1 (timeout: 1)" in out


def _no_eval(tmp_path: Path) -> Path:
    """An eval file with no questions, so the trace CLI reads only the traces."""
    run = evaluate(
        "demo", "dev", [], _FakeSearch(), QuoteBestHit(_FakeSearch(), {}), git_commit="x"
    )
    return write_result(run, results_dir=tmp_path / "results")


def test_a_search_whose_embedding_model_is_off_is_recorded_too():
    class Off:
        def search(self, question, k=5, doc_ids=None):
            raise ModelUnavailable("bge-m3 at http://localhost: nothing answers.", "no_server")

    answerer = ModelAnswerer(Off(), lambda name: _Down(), {"law": "Law"})
    with pytest.raises(ModelUnavailable):
        answerer.ask("Wie schnell melden?")
    trace = answerer.last_trace
    assert trace is not None and (trace.status, trace.error, trace.tries) == (
        "error",
        "no_server",
        0,
    )


def _entry(model: str, status: str = "answered", total: float = 2.0, error=None) -> TraceEntry:
    return TraceEntry(
        timestamp="2026-12-19T00:00:01Z",
        model=model,
        status=status,
        search_seconds=0.1,
        model_seconds=total - 0.1,
        total_seconds=total,
        tries=1,
        error=error,
    )


def test_failed_calls_are_counted_and_the_slowest_includes_them():
    summary = summarize_traces([_entry("qwen-4b"), _entry("qwen-4b", "error", 300.0, "timeout")])
    assert (summary.answered, summary.errors, summary.error_counts) == (1, 1, {"timeout": 1})
    assert summary.max_total_seconds == pytest.approx(300.0)


def test_the_money_cost_is_zero_only_for_models_known_to_be_free():
    free = format_trace_report(summarize_traces([_entry("qwen-4b")]), free={"qwen-4b"})
    assert "API money cost         0: every model here is free" in free
    mixed = summarize_traces([_entry("qwen-4b"), _entry("cloud-big")])
    unknown = format_trace_report(mixed, free={"qwen-4b"})
    assert "no price for cloud-big" in unknown and "API money cost         0" not in unknown
    # A run of the word-matching baseline is free whatever models.toml says.
    pack = load_pack("demo")
    search = KeywordSearcher(load_text_pack(pack))
    titles = {d.id: d.title for d in pack.documents}
    questions = load_questions("demo", "dev")
    run = evaluate("demo", "dev", questions, search, QuoteBestHit(search, titles), git_commit="x")
    assert run.chat_model == "baseline"
    assert "0: every model here is free" in format_eval_cost_report(summarize_eval_run(run))
    paid = summarize_eval_run(run).model_copy(update={"chat_model": "cloud-big"})
    assert "no price for cloud-big" in format_eval_cost_report(paid, free={"qwen-4b"})
