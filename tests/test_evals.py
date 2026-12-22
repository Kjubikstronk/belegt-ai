"""Tests for the evaluation dataset and scorer."""

import subprocess

import pytest
from pydantic import ValidationError

from belegt.baseline import KeywordSearcher, QuoteBestHit, load_text_pack
from belegt.contract import Answer, Citation, Hit, Passage
from belegt.evals import (
    EvalRun,
    ExpectedSource,
    Question,
    contains_all_facts,
    current_git_commit,
    evaluate,
    format_report,
    load_questions,
    write_result,
)
from belegt.evals.__main__ import main
from belegt.packs import load_pack, read_passages


def _hit(doc_id: str, section: str, text: str = "text", score: float = 1.0) -> Hit:
    return Hit(
        passage=Passage(id=f"{doc_id}:{section}", doc_id=doc_id, section=section, text=text),
        score=score,
    )


def _cite(doc_id: str, section: str, quote: str) -> Citation:
    return Citation(
        passage_id=f"{doc_id}:{section}",
        doc_id=doc_id,
        doc_title=doc_id.upper(),
        section=section,
        point="",
        page=None,
        quote=quote,
    )


class _StubSearcher:
    def __init__(self, hits_by_question: dict[str, list[Hit]]):
        self._hits = hits_by_question

    def search(self, question: str, k: int = 5, doc_ids=None) -> list[Hit]:
        return self._hits.get(question, [])[:k]


class _StubAnswerer:
    def __init__(self, answers_by_question: dict[str, Answer]):
        self._answers = answers_by_question
        self.seen_models: list[str | None] = []

    def ask(self, question: str, model: str | None = None, doc_ids=None) -> Answer:
        self.seen_models.append(model)
        return self._answers[question]


def test_hand_worked_scores_for_made_up_answers():
    questions = [
        # Q1: rank 1 hit, right source, 24h in answer + 10M ONLY in quote ->
        # facts_in_answer=False, facts=True
        Question(
            id="t1",
            split="dev",
            kind="fact",
            question="Q1",
            expect=[ExpectedSource(doc_id="nisg", section="§ 34")],
            must_contain=["24 Stunden", "10 000 000 EUR"],
        ),
        # Q2: rank 3 hit (hit@1=False, hit@5=True), right source (normalized), missing 1 fact
        Question(
            id="t2",
            split="dev",
            kind="fact",
            question="Q2",
            expect=[ExpectedSource(doc_id="dsgvo", section="Art. 33")],
            must_contain=["72 Stunden", "Aufsichtsbehörde"],
        ),
        # Q3: not in top 5, wrong source cited, answer text has fact ->
        # facts_in_answer=True, facts=True
        Question(
            id="t3",
            split="dev",
            kind="fact",
            question="Q3",
            expect=[ExpectedSource(doc_id="ki-vo", section="Art. 113")],
            must_contain=["2. Dezember 2027"],
        ),
        # Q4: rank 1 hit, but answerer wrongly says not_found
        Question(
            id="t4",
            split="dev",
            kind="fact",
            question="Q4",
            expect=[ExpectedSource(doc_id="dora", section="Art. 64")],
            must_contain=["17. Januar 2025"],
        ),
        # Q5: unanswerable, model correctly says not_found
        Question(
            id="t5",
            split="dev",
            kind="not_found",
            question="Q5",
            expect=[],
            must_contain=[],
        ),
        # Q6: unanswerable, model wrongly answers
        Question(
            id="t6",
            split="dev",
            kind="not_found",
            question="Q6",
            expect=[],
            must_contain=[],
        ),
    ]

    searcher = _StubSearcher(
        {
            "Q1": [_hit("nisg", "§ 34"), _hit("nis2", "Art. 23")],
            "Q2": [_hit("nis2", "Art. 23"), _hit("dora", "Art. 19"), _hit("dsgvo", "Artikel 33")],
            "Q3": [_hit("ki-vo", "Art. 11")],  # Art. 11 != Art. 113
            "Q4": [_hit("dora", "Art. 64")],
            "Q5": [_hit("nisg", "§ 29")],
            "Q6": [_hit("dora", "Art. 19")],
        }
    )
    answerer = _StubAnswerer(
        {
            "Q1": Answer(
                question="Q1",
                status="answered",
                text="Binnen 24 Stunden melden.",
                citations=[_cite("nisg", "§ 34", "Strafe bis 10\u00a0000\u00a0000\u00a0EUR.")],
                model="fake-chat",
                seconds=1.0,
            ),
            "Q2": Answer(
                question="Q2",
                status="answered",
                text="Innerhalb von 72 Stunden.",
                citations=[_cite("dsgvo", "Art.33", "binnen 72 Stunden zu melden")],
                model="fake-chat",
                seconds=2.0,
            ),
            "Q3": Answer(
                question="Q3",
                status="answered",
                text="Ab dem 2. Dezember 2027.",
                citations=[_cite("ki-vo", "Art. 11", "nicht die richtige Stelle")],
                model="fake-chat",
                seconds=5.0,
            ),
            "Q4": Answer(
                question="Q4",
                status="not_found",
                text="Nicht gefunden, 17. Januar 2025.",  # must NOT count for facts
                citations=[],
                model="fake-chat",
                seconds=3.0,
            ),
            "Q5": Answer(
                question="Q5",
                status="not_found",
                text="Nicht gefunden.",
                citations=[],
                model="fake-chat",
                seconds=0.5,
            ),
            "Q6": Answer(
                question="Q6",
                status="answered",
                text="Die Gebühr beträgt 100 EUR.",
                citations=[_cite("dora", "Art. 19", "irgendein Zitat")],
                model="fake-chat",
                seconds=10.0,
            ),
        }
    )

    run = evaluate(
        pack="eu-recht",
        split="dev",
        questions=questions,
        searcher=searcher,
        answerer=answerer,
        searcher_name="stub-search",
        answerer_name="stub-answer",
        model="fake-chat",
        embed_model="stub-embed",
        git_commit="abc1234",
    )

    assert answerer.seen_models == ["fake-chat"] * 6
    s = run.summary
    assert (s.total_questions, s.answerable, s.unanswerable) == (6, 4, 2)
    assert (s.hit_at_1.count, s.hit_at_1.total, s.hit_at_1.rate) == (2, 4, 0.5)
    assert (s.hit_at_5.count, s.hit_at_5.total, s.hit_at_5.rate) == (3, 4, 0.75)
    assert (s.right_source.count, s.right_source.total, s.right_source.rate) == (2, 4, 0.5)
    assert (s.facts_in_answer.count, s.facts_in_answer.total, s.facts_in_answer.rate) == (
        1,
        4,
        0.25,
    )
    assert (s.facts.count, s.facts.total, s.facts.rate) == (2, 4, 0.5)
    assert (s.correct_not_found.count, s.correct_not_found.total, s.correct_not_found.rate) == (
        1,
        2,
        0.5,
    )
    assert (s.wrong_not_found.count, s.wrong_not_found.total, s.wrong_not_found.rate) == (
        1,
        4,
        0.25,
    )
    # Sorted seconds: [0.5, 1.0, 2.0, 3.0, 5.0, 10.0] -> median 2.5, max 10.0
    assert s.median_seconds == pytest.approx(2.5)
    assert s.max_seconds == pytest.approx(10.0)
    assert run.git_commit == "abc1234"
    assert run.chat_model == "fake-chat"
    assert run.embed_model == "stub-embed"

    report = format_report(run)
    assert "facts (answer)" in report
    assert "facts (answer+quotes)" in report
    assert "2 of 4 (50.0%)" in report
    assert "3 of 4 (75.0%)" in report
    assert "1 of 2 (50.0%)" in report
    assert "1 of 4 (25.0%)" in report
    assert "2.50s" in report and "10.00s" in report


def test_wrong_answer_with_right_quote_fails_facts_in_answer():
    q = Question(
        id="inj",
        split="dev",
        kind="fact",
        question="Bis wann muss die Frühwarnung raus?",
        expect=[ExpectedSource(doc_id="nisg", section="§ 34")],
        must_contain=["24 Stunden"],
    )
    ans = Answer(
        question=q.question,
        status="answered",
        text="Die Frist beträgt 72 Stunden.",
        citations=[_cite("nisg", "§ 34", "innerhalb von 24 Stunden eine Frühwarnung")],
        model="fake",
        seconds=0.5,
    )
    run = evaluate(
        "eu-recht",
        "dev",
        [q],
        _StubSearcher({q.question: [_hit("nisg", "§ 34")]}),
        _StubAnswerer({q.question: ans}),
        git_commit="abc",
    )
    r = run.results[0]
    assert r.right_source is True
    assert r.facts_in_answer is False
    assert r.facts is True


def test_a_fact_may_be_written_in_german_or_in_english():
    def has(text, *facts):
        answer = Answer(
            question="?", status="answered", text=text, citations=[], model="m", seconds=0
        )
        return contains_all_facts(answer, facts, include_quotes=False)

    deadline = "72 Stunden|72 hours"
    assert has("Within 72 hours.", deadline) and has("Binnen 72 Stunden.", deadline)
    assert not has("Within 172 hours.", deadline)
    assert not has("Within 72 hours.", deadline, "24 Stunden|24 hours")  # every fact counts
    assert has("Up to EUR 35,000,000.", "35 000 000 EUR|EUR 35 000 000")


def test_fact_matching_respects_word_and_number_boundaries_and_thousands():
    def ans(text: str) -> Answer:
        return Answer(
            question="q", status="answered", text=text, citations=[], model="m", seconds=0
        )

    # Must not match inside longer numbers, decimals, hyphenated words, or CELEX IDs
    assert not contains_all_facts(ans("Die Frist beträgt 124 Stunden."), ["24 Stunden"])
    assert not contains_all_facts(ans("Die Frist beträgt 240 Stunden."), ["24"])
    assert not contains_all_facts(ans("Geldbußen von mindestens 1,4 %."), ["4 %"])
    assert not contains_all_facts(ans("Geldbußen von mindestens 0,7 %."), ["7 %"])
    assert not contains_all_facts(ans("Geldbußen von mindestens 1,4 %."), ["1"])
    assert not contains_all_facts(ans("Gilt ab dem 17.10.2024."), ["10"])
    assert not contains_all_facts(ans("Richtlinie (EU) 2022/2555."), ["2555"])
    assert not contains_all_facts(ans("Das System ist unzulässig."), ["zulässig"])
    assert not contains_all_facts(ans("Nicht-öffentliche Stellen."), ["öffentliche"])
    assert contains_all_facts(ans("Die Frist beträgt 24 Stunden."), ["24 Stunden"])
    assert contains_all_facts(ans("Geldbußen von mindestens 1,4 %."), ["1,4 %"])
    assert contains_all_facts(ans("Geldbußen von bis zu 4 %."), ["4 %"])
    assert contains_all_facts(ans("Richtlinie (EU) 2022/2555."), ["2022/2555"])

    # German thousands separators should match spaces and dots alike
    assert contains_all_facts(ans("Bis zu 10.000.000 EUR Geldbuße."), ["10 000 000 EUR"])
    assert contains_all_facts(ans("Bis zu 10\u00a0000\u00a0000 EUR Geldbuße."), ["10 000 000 EUR"])
    assert contains_all_facts(ans("Bis zu 50.000 EUR Strafe."), ["50 000 EUR"])
    # Dates must not be broken by thousands normalization
    assert contains_all_facts(ans("Gilt ab dem 2. Dezember 2027."), ["2. Dezember 2027"])
    assert contains_all_facts(ans("Umsetzung bis 17.10.2024."), ["17.10.2024"])


def test_current_git_commit_marks_dirty_working_tree(tmp_path):
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "a.txt").write_text("hi\n", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-m", "init")

    clean = current_git_commit(tmp_path)
    assert clean != "unknown" and not clean.endswith("-dirty")

    (tmp_path / "a.txt").write_text("changed\n", encoding="utf-8")
    dirty = current_git_commit(tmp_path)
    assert dirty == f"{clean}-dirty"


def test_rank_six_does_not_count_for_hit_at_five_and_multi_expect_matches_any():
    questions = [
        Question(
            id="m1",
            split="dev",
            kind="fact",
            question="M1",
            expect=[
                ExpectedSource(doc_id="dora", section="Art. 6"),
                ExpectedSource(doc_id="dora", section="Art. 24"),
            ],
            must_contain=["jährlich"],
        ),
        Question(
            id="m2",
            split="dev",
            kind="fact",
            question="M2",
            expect=[ExpectedSource(doc_id="nis2", section="Art. 23")],
            must_contain=["24 Stunden"],
        ),
    ]
    searcher = _StubSearcher(
        {
            "M1": [_hit("dora", "Art. 24")],
            "M2": [_hit("nis2", f"Art. {i}") for i in range(1, 6)] + [_hit("nis2", "Art. 23")],
        }
    )
    answerer = _StubAnswerer(
        {
            "M1": Answer(
                question="M1",
                status="answered",
                text="Mindestens einmal jährlich.",
                citations=[_cite("dora", "Art. 24", "mindestens einmal jährlich")],
                model="m",
                seconds=0.2,
            ),
            "M2": Answer(
                question="M2",
                status="not_found",
                text="nichts",
                citations=[],
                model="m",
                seconds=0.3,
            ),
        }
    )
    run = evaluate("eu-recht", "dev", questions, searcher, answerer, git_commit="x")
    assert run.results[0].hit_at_1 is True and run.results[0].right_source is True
    assert run.results[1].hit_at_5 is False


def test_empty_run_and_non_overwriting_result_files(tmp_path):
    run = evaluate(
        "demo",
        "dev",
        [],
        _StubSearcher({}),
        _StubAnswerer({}),
        git_commit="abc",
    )
    assert run.summary.total_questions == 0
    assert run.summary.median_seconds == 0.0 and run.summary.max_seconds == 0.0

    first = write_result(run, results_dir=tmp_path)
    second = write_result(run, results_dir=tmp_path)
    assert first != second and first.exists() and second.exists()


def test_cli_reports_missing_ingested_passages_cleanly(tmp_path, capsys, monkeypatch):
    # The eu-recht passages are committed, so point the CLI at a place without them.
    missing = lambda pack, doc, root=None: tmp_path / f"{doc.id}.jsonl"  # noqa: E731
    monkeypatch.setattr("belegt.packs.passages_file", missing)
    rc = main(["eu-recht", "--split", "dev", "--results-dir", str(tmp_path)])
    assert rc == 1
    assert "belegt.ingest eu-recht" in capsys.readouterr().err


def test_question_validation_keeps_not_found_and_answerable_consistent():
    with pytest.raises(ValidationError):
        Question(
            id="bad1",
            split="dev",
            kind="not_found",
            question="?",
            expect=[ExpectedSource(doc_id="nisg", section="§ 34")],
            must_contain=[],
        )
    with pytest.raises(ValidationError):
        Question(
            id="bad2",
            split="dev",
            kind="fact",
            question="?",
            expect=[],
            must_contain=["x"],
        )
    with pytest.raises(ValidationError):
        Question(
            id="bad3",
            split="dev",
            kind="fact",
            question="?",
            expect=[ExpectedSource(doc_id="nisg", section="§ 34")],
            must_contain=[],
        )
    with pytest.raises(ValidationError):
        Question(
            id="bad4",
            split="dev",
            kind="not_found",
            question="?",
            expect=[],
            must_contain=["x"],
        )


def test_write_result_round_trips_json(tmp_path):
    questions = [
        Question(
            id="q1",
            split="dev",
            kind="fact",
            question="Q1",
            expect=[ExpectedSource(doc_id="doc", section="1")],
            must_contain=["ok"],
        )
    ]
    run = evaluate(
        pack="demo",
        split="dev",
        questions=questions,
        searcher=_StubSearcher({"Q1": [_hit("doc", "1")]}),
        answerer=_StubAnswerer(
            {
                "Q1": Answer(
                    question="Q1",
                    status="answered",
                    text="ok",
                    citations=[_cite("doc", "1", "ok")],
                    model="baseline",
                    seconds=0.1,
                )
            }
        ),
        git_commit="deadbee",
    )
    out = write_result(run, results_dir=tmp_path)
    assert out.exists() and out.suffix == ".json"
    loaded = EvalRun.model_validate_json(out.read_text(encoding="utf-8"))
    assert loaded == run


def test_baseline_scores_on_demo_pack():
    pack = load_pack("demo")
    passages = load_text_pack(pack)
    searcher = KeywordSearcher(passages)
    answerer = QuoteBestHit(searcher, {d.id: d.title for d in pack.documents})
    questions = load_questions("demo", "dev")

    run = evaluate("demo", "dev", questions, searcher, answerer, git_commit="test")
    assert run.chat_model == "baseline"
    assert run.embed_model is None
    assert run.summary.answerable == 3
    assert run.summary.unanswerable == 1
    assert run.summary.hit_at_1.count == 3
    assert run.summary.right_source.count == 3
    assert run.summary.facts_in_answer.count == 3
    assert run.summary.facts.count == 3
    assert run.summary.correct_not_found.count == 1
    assert run.summary.wrong_not_found.count == 0


def test_cli_runs_dev_by_default_and_warns_on_test_split(tmp_path, capsys):
    rc_dev = main(["demo", "--results-dir", str(tmp_path)])
    assert rc_dev == 0
    out_dev = capsys.readouterr().out
    assert "not for tuning" not in out_dev.lower()
    assert "3 of 3" in out_dev

    rc_test = main(["demo", "--split", "test", "--results-dir", str(tmp_path)])
    assert rc_test == 0
    out_test = capsys.readouterr().out
    assert "not for tuning" in out_test.lower()
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_eu_recht_question_bank_matches_requirements():
    dev = load_questions("eu-recht", "dev")
    test = load_questions("eu-recht", "test")
    assert len(dev) == 25 and len(test) == 25

    all_ids = [q.id for q in dev + test]
    assert len(all_ids) == len(set(all_ids)) == 50

    expected_docs = {d.id for d in load_pack("eu-recht").documents}
    for split_qs in (dev, test):
        assert sum(q.kind != "not_found" for q in split_qs) == 20
        assert sum(q.kind == "not_found" for q in split_qs) == 5
        assert any(q.kind == "yes_no" for q in split_qs)
        covered = {ref.doc_id for q in split_qs for ref in q.expect}
        assert covered == expected_docs
        for q in split_qs:
            for fact in q.must_contain:
                assert fact.casefold() not in q.question.casefold(), (
                    f"{q.id} leaks fact {fact!r} in question"
                )


def test_eu_recht_expected_sections_and_facts_exist_in_passages():
    """Every answerable eu-recht question must match real committed passages and fact tokens."""
    pack = load_pack("eu-recht")
    passages = read_passages(pack)
    by_section: dict[tuple[str, str], list[str]] = {}
    for p in passages:
        by_section.setdefault((p.doc_id, p.section), []).append(p.text)

    questions = load_questions("eu-recht", "dev") + load_questions("eu-recht", "test")
    for q in questions:
        if not q.answerable:
            continue
        texts: list[str] = []
        for ref in q.expect:
            key = (ref.doc_id, ref.section)
            assert key in by_section, f"{q.id}: expected section {key} missing from passages"
            texts.extend(by_section[key])
        probe = Answer(
            question=q.question,
            status="answered",
            text=" ".join(texts),
            citations=[],
            model="probe",
            seconds=0.0,
        )
        assert contains_all_facts(probe, q.must_contain, include_quotes=False), (
            f"{q.id}: must_contain {q.must_contain!r} not all matched in {q.expect!r}"
        )
