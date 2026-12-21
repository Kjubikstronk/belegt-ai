"""Tests for multi-law evaluation scoring and the 10-question cross-law bank (#15)."""

import pytest
from pydantic import ValidationError

from belegt.contract import Answer, Citation, Hit, Passage
from belegt.evals import (
    ExpectedSource,
    Question,
    contains_all_facts,
    load_questions,
    score_question,
)
from belegt.packs import load_pack, read_passages


def _hit(doc_id: str, section: str, text: str = "text") -> Hit:
    return Hit(
        passage=Passage(id=f"{doc_id}:{section}", doc_id=doc_id, section=section, text=text),
        score=1.0,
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


def test_multi_law_question_requires_at_least_two_distinct_laws():
    with pytest.raises(ValidationError, match="two distinct"):
        Question(
            id="bad1",
            split="dev",
            kind="multi_law",
            question="Nur ein Gesetz?",
            expect=[
                ExpectedSource(doc_id="dora", section="Art. 19"),
                ExpectedSource(doc_id="dora", section="Art. 26"),
            ],
            must_contain=["Erstmeldung"],
        )


def test_multi_law_scoring_requires_all_expected_laws_for_right_source_and_hit_at_5():
    q = Question(
        id="ml1",
        split="dev",
        kind="multi_law",
        question="Bank mit Datenpanne?",
        expect=[
            ExpectedSource(doc_id="dora", section="Art. 19"),
            ExpectedSource(doc_id="dsgvo", section="Art. 33"),
        ],
        must_contain=["Erstmeldung", "72 Stunden"],
    )

    # Finding/citing only ONE of the two laws must NOT count as right_source or hit_at_5.
    one_law_hits = [_hit("dora", "Art. 19"), _hit("dora", "Art. 20")]
    one_law_answer = Answer(
        question=q.question,
        status="answered",
        text="Erstmeldung und 72 Stunden.",
        citations=[_cite("dora", "Art. 19", "Erstmeldung")],
        model="fake",
        seconds=1.0,
    )
    partial = score_question(q, one_law_hits, one_law_answer)
    assert partial.hit_at_1 is True
    assert partial.hit_at_5 is False
    assert partial.right_source is False

    # Finding and citing BOTH expected laws succeeds.
    both_hits = [_hit("dora", "Art. 19"), _hit("dsgvo", "Art. 33")]
    both_answer = Answer(
        question=q.question,
        status="answered",
        text="Erstmeldung an die Behörde und binnen 72 Stunden melden.",
        citations=[
            _cite("dora", "Art. 19", "Erstmeldung"),
            _cite("dsgvo", "Art. 33", "binnen 72 Stunden"),
        ],
        model="fake",
        seconds=2.0,
    )
    full = score_question(q, both_hits, both_answer)
    assert full.hit_at_1 is True
    assert full.hit_at_5 is True
    assert full.right_source is True
    assert full.facts is True


def test_eu_recht_multi_law_bank_has_10_verified_cross_law_questions():
    dev = load_questions("eu-recht", "dev", filename="multi_law.jsonl")
    test = load_questions("eu-recht", "test", filename="multi_law.jsonl")
    assert len(dev) == 5 and len(test) == 5

    all_qs = dev + test
    assert len({q.id for q in all_qs}) == 10
    assert all(q.kind == "multi_law" for q in all_qs)

    expected_docs = {d.id for d in load_pack("eu-recht").documents}
    for split_qs in (dev, test):
        covered = {ref.doc_id for q in split_qs for ref in q.expect}
        assert covered == expected_docs

    passages = read_passages(load_pack("eu-recht"))
    by_section: dict[tuple[str, str], list[str]] = {}
    for p in passages:
        by_section.setdefault((p.doc_id, p.section), []).append(p.text)

    for q in all_qs:
        assert len({ref.doc_id for ref in q.expect}) >= 2, q.id
        for fact in q.must_contain:
            assert fact.casefold() not in q.question.casefold(), (
                f"{q.id} leaks fact {fact!r} in question"
            )
        texts: list[str] = []
        for ref in q.expect:
            key = (ref.doc_id, ref.section)
            assert key in by_section, f"{q.id}: missing section {key}"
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
