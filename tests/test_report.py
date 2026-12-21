"""Tests for the deterministic docs/results.md generator and #7 dev ablation hooks."""

import json

import httpx
import pytest

from belegt.answer import ModelAnswerer
from belegt.contract import Answer, Citation, Hit, Passage
from belegt.evals import (
    ExpectedSource,
    Question,
    evaluate,
    write_result,
)
from belegt.evals.report import (
    AblationEntry,
    MistakeNote,
    ReportNotes,
    load_report_notes,
    render_results_markdown,
)
from belegt.evals.report import main as report_main
from belegt.models import ModelRegistry, TokenUsage
from belegt.trace import TraceEntry

PASSAGE = "Betreiber melden einen Vorfall innerhalb von 24 Stunden an die Behörde."


class _Search:
    def __init__(self, *passages: Passage):
        self.hits = [Hit(passage=p, score=1.0) for p in passages]

    def search(self, question: str, k: int = 5, doc_ids=None) -> list[Hit]:
        return self.hits[:k]


class _Chat:
    name = "qwen-4b"

    def __init__(self, reply: dict, usage: TokenUsage | None = None):
        self._reply = reply
        self.last_usage = usage

    def complete_json(self, system, user, schema):
        return self._reply


def test_model_answerer_check_numbers_toggle_for_dev_ablation():
    p = Passage(id="law:1", doc_id="law", section="Art. 1", text=PASSAGE)
    reply = {
        "status": "answered",
        "answer": "Innerhalb von 72 Stunden.",  # 72 is not in quote (which says 24)
        "quotes": [{"passage": 1, "quote": PASSAGE}],
    }
    strict = ModelAnswerer(_Search(p), lambda _: _Chat(reply), {"law": "Law"}, check_numbers=True)
    relaxed = ModelAnswerer(_Search(p), lambda _: _Chat(reply), {"law": "Law"}, check_numbers=False)

    assert strict.ask("Wie schnell melden?").status == "not_found"
    assert relaxed.ask("Wie schnell melden?").status == "answered"


def test_model_registry_chat_merges_extra_body_override_without_mutating_config(tmp_path):
    cfg = tmp_path / "models.toml"
    cfg.write_text(
        'default_chat = "free"\n'
        'default_embed = "emb"\n'
        "[chat.free]\n"
        'base_url = "http://local/v1"\n'
        'model = "qwen"\n'
        "paid = false\n"
        'extra_body = { reasoning_effort = "none" }\n'
        "[embed.emb]\n"
        'base_url = "http://local/v1"\n'
        'model = "e"\n'
        "dim = 2\n"
        "paid = false\n",
        encoding="utf-8",
    )
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    reg = ModelRegistry(cfg, {}, httpx.Client(transport=httpx.MockTransport(handler)))
    reg.chat("free", extra_body={"presence_penalty": 0}).complete_json("s", "u", {})
    reg.chat("free").complete_json("s", "u", {})

    assert seen[0]["reasoning_effort"] == "none"
    assert seen[0]["presence_penalty"] == 0
    assert "presence_penalty" not in seen[1]


def _make_run_file(
    tmp_path,
    *,
    pack: str = "eu-recht",
    split: str = "test",
    model: str = "qwen-4b",
    searcher_name: str = "HybridSearcher",
    embed_model: str | None = "bge-m3",
    git_commit: str = "abc1234",
    right_q1: bool = True,
    with_trace: bool = True,
):
    q1 = Question(
        id="q01",
        split=split,
        kind="fact",
        question="Wie schnell melden?",
        expect=[ExpectedSource(doc_id="nisg", section="§ 34")],
        must_contain=["24 Stunden"],
    )
    q2 = Question(
        id="q02",
        split=split,
        kind="not_found",
        question="Wie hoch ist die Gebühr?",
        expect=[],
        must_contain=[],
    )
    p1 = Passage(id="nisg:par34:2.1", doc_id="nisg", section="§ 34", text=PASSAGE)

    class _StubAnswerer:
        def __init__(self):
            self.last_trace: TraceEntry | None = None

        def ask(self, question, model=None, doc_ids=None):
            if "melden" in question:
                if with_trace:
                    self.last_trace = TraceEntry(
                        timestamp="2026-12-19T00:00:00Z",
                        model=model or "baseline",
                        status="answered" if right_q1 else "not_found",
                        search_seconds=0.05,
                        model_seconds=4.0 if model != "baseline" else 0.0,
                        total_seconds=4.05 if model != "baseline" else 0.05,
                        tokens_in=500 if model != "baseline" else 0,
                        tokens_out=60 if model != "baseline" else 0,
                        tries=1 if model != "baseline" else 0,
                        refusals=[],
                    )
                if right_q1:
                    return Answer(
                        question=question,
                        status="answered",
                        text="Innerhalb von 24 Stunden.",
                        citations=[
                            Citation(
                                passage_id=p1.id,
                                doc_id="nisg",
                                doc_title="NISG 2026",
                                section="§ 34",
                                point="",
                                page=None,
                                quote=PASSAGE,
                            )
                        ],
                        model=model or "baseline",
                        seconds=4.05 if model != "baseline" else 0.05,
                    )
                return Answer(
                    question=question,
                    status="not_found",
                    text="Nicht gefunden.",
                    citations=[],
                    model=model or "baseline",
                    seconds=4.05,
                )
            if with_trace:
                self.last_trace = TraceEntry(
                    timestamp="2026-12-19T00:00:01Z",
                    model=model or "baseline",
                    status="not_found",
                    search_seconds=0.04,
                    model_seconds=2.0 if model != "baseline" else 0.0,
                    total_seconds=2.04 if model != "baseline" else 0.04,
                    tokens_in=300 if model != "baseline" else 0,
                    tokens_out=20 if model != "baseline" else 0,
                    tries=1 if model != "baseline" else 0,
                    refusals=[],
                )
            return Answer(
                question=question,
                status="not_found",
                text="Nicht gefunden.",
                citations=[],
                model=model or "baseline",
                seconds=2.04 if model != "baseline" else 0.04,
            )

    run = evaluate(
        pack=pack,
        split=split,
        questions=[q1, q2],
        searcher=_Search(p1),
        answerer=_StubAnswerer(),
        searcher_name=searcher_name,
        model=model,
        embed_model=embed_model,
        git_commit=git_commit,
    )
    return write_result(run, results_dir=tmp_path)


def test_render_results_markdown_builds_table_ablations_and_validates_mistakes(tmp_path):
    base_file = _make_run_file(
        tmp_path,
        model="baseline",
        searcher_name="KeywordSearcher",
        embed_model=None,
        right_q1=False,
    )
    embed_base = _make_run_file(
        tmp_path,
        model="baseline",
        searcher_name="pg-meaning",
        embed_model="qwen-embed",
        right_q1=True,
    )
    qwen_file = _make_run_file(tmp_path, model="qwen-4b", right_q1=True)
    ablation_file = _make_run_file(tmp_path, split="dev", model="qwen-4b", right_q1=True)

    notes = ReportNotes(
        title="Model comparison on EU law (eu-recht)",
        hardware="AMD Ryzen 5 8640U (6C/12T), 16 GB RAM, Windows 11, Ollama 0.40.24 (CPU)",
        runs=[base_file.name, embed_base.name, qwen_file.name],
        ablations=[AblationEntry(label="number check ON (dev)", run_file=ablation_file.name)],
        ablation_note="Keeping number check ON caught an altered fine.",
        mistakes=[
            MistakeNote(
                question_id="q01",
                run_file=base_file.name,
                why="Keyword baseline missed inflected wording and returned not_found.",
            )
        ],
        recommendation=(
            "Use `qwen-4b` as default: highest accuracy on `test` with acceptable latency."
        ),
        limits=[
            "25 test questions cannot catch rare phrasing shifts or multi-hop legal reasoning."
        ],
        model_sizes={"qwen-4b": "4.2B (3.3 GB Q4_K_M)", "baseline": "0 (word match)"},
    )

    md = render_results_markdown(notes, results_dir=tmp_path)
    assert "# Model comparison on EU law (eu-recht)" in md
    assert "AMD Ryzen 5 8640U" in md
    assert f"../evals/results/{base_file.name}" in md
    assert f"../evals/results/{embed_base.name}" in md
    assert f"../evals/results/{qwen_file.name}" in md
    assert "0 chat + 0.60B (0.6 GB Q8_0)" in md
    assert "Hit@1 / @5" in md
    assert "4.2B (3.3 GB Q4_K_M)" in md
    assert "1/1 (100%)" in md
    assert "0/1 (0%)" in md
    assert "number check ON (dev)" in md
    assert "Keeping number check ON caught an altered fine." in md
    assert "q01" in md and "Keyword baseline missed" in md
    assert "Use `qwen-4b` as default" in md
    assert "25 test questions" in md


def test_report_rejects_mixed_splits_dirty_commits_and_unknown_mistakes(tmp_path):
    dev_file = _make_run_file(tmp_path, split="dev", model="qwen-4b")
    test_file = _make_run_file(tmp_path, split="test", model="qwen-4b")
    dirty_file = _make_run_file(tmp_path, split="test", model="qwen-4b", git_commit="abc1234-dirty")

    with pytest.raises(ValueError, match="split"):
        render_results_markdown(
            ReportNotes(
                title="t",
                hardware="h",
                runs=[dev_file.name, test_file.name],
                recommendation="r",
                limits=["l"],
            ),
            results_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="dirty"):
        render_results_markdown(
            ReportNotes(
                title="t",
                hardware="h",
                runs=[dirty_file.name],
                recommendation="r",
                limits=["l"],
            ),
            results_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="q99"):
        render_results_markdown(
            ReportNotes(
                title="t",
                hardware="h",
                runs=[test_file.name],
                mistakes=[MistakeNote(question_id="q99", run_file=test_file.name, why="nope")],
                recommendation="r",
                limits=["l"],
            ),
            results_dir=tmp_path,
        )


def test_report_cli_reads_toml_and_writes_markdown(tmp_path):
    run_file = _make_run_file(tmp_path, split="dev", model="qwen-4b")
    notes_file = tmp_path / "notes.toml"
    notes_file.write_text(
        'title = "Results"\n'
        'hardware = "Test CPU, 16 GB RAM"\n'
        f'runs = ["{run_file.name}"]\n'
        'recommendation = "Pick qwen-4b."\n'
        'limits = ["Small sample size."]\n',
        encoding="utf-8",
    )
    loaded = load_report_notes(notes_file)
    assert loaded.runs == [run_file.name]

    out_md = tmp_path / "results.md"
    rc = report_main(
        ["--notes", str(notes_file), "--results-dir", str(tmp_path), "--out", str(out_md)]
    )
    assert rc == 0
    assert b"\r\n" not in out_md.read_bytes()
    written = out_md.read_text(encoding="utf-8")
    assert "Pick qwen-4b." in written and run_file.name in written
