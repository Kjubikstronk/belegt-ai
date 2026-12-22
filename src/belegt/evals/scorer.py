"""Score a Searcher and Answerer against a question file, without an AI judge."""

import re
import statistics
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from ..contract import Answer, Answerer, Citation, Hit, Searcher
from ..trace.trace import TraceEntry

ROOT = Path(__file__).resolve().parents[3]
EVALS_DIR = ROOT / "evals"
RESULTS_DIR = EVALS_DIR / "results"


class ExpectedSource(BaseModel):
    doc_id: str
    section: str


class Question(BaseModel):
    id: str
    split: Literal["dev", "test"]
    kind: Literal["fact", "scope", "yes_no", "multi_law", "not_found"]
    question: str
    expect: list[ExpectedSource]
    must_contain: list[str]
    note: str = ""

    @model_validator(mode="after")
    def _check_expect_matches_kind(self) -> "Question":
        if self.kind == "not_found":
            if self.expect or self.must_contain:
                raise ValueError(f"{self.id}: not_found question must have empty expect and facts")
        else:
            if not self.expect:
                raise ValueError(
                    f"{self.id}: answerable question needs at least one expected source"
                )
            if not self.must_contain:
                raise ValueError(f"{self.id}: answerable question needs at least one must_contain")
            if self.kind == "multi_law" and len({ref.doc_id for ref in self.expect}) < 2:
                raise ValueError(f"{self.id}: multi_law question needs at least two distinct laws")
        return self

    @property
    def answerable(self) -> bool:
        return self.kind != "not_found"


class QuestionResult(BaseModel):
    id: str
    split: Literal["dev", "test"]
    kind: Literal["fact", "scope", "yes_no", "multi_law", "not_found"]
    question: str
    expect: list[ExpectedSource]
    must_contain: list[str]
    retrieved: list[ExpectedSource]
    status: Literal["answered", "not_found"]
    answer: str
    citations: list[Citation]
    seconds: float
    hit_at_1: bool | None
    hit_at_5: bool | None
    right_source: bool | None
    facts_in_answer: bool | None
    facts: bool | None
    correct_not_found: bool | None
    wrong_not_found: bool | None
    trace: TraceEntry | None = None


class CountRate(BaseModel):
    count: int
    total: int
    rate: float

    @classmethod
    def of(cls, count: int, total: int) -> "CountRate":
        return cls(count=count, total=total, rate=(count / total) if total else 0.0)

    def display(self) -> str:
        return f"{self.count} of {self.total} ({self.rate * 100:.1f}%)"


class Summary(BaseModel):
    total_questions: int
    answerable: int
    unanswerable: int
    hit_at_1: CountRate
    hit_at_5: CountRate
    right_source: CountRate
    facts_in_answer: CountRate
    facts: CountRate
    correct_not_found: CountRate
    wrong_not_found: CountRate
    median_seconds: float
    max_seconds: float


class EvalRun(BaseModel):
    pack: str
    split: Literal["dev", "test"]
    questions_file: str = "questions.jsonl"
    timestamp: str
    git_commit: str
    searcher: str
    answerer: str
    chat_model: str
    embed_model: str | None = None
    summary: Summary
    results: list[QuestionResult]


def normalize_section(section: str) -> str:
    """Normalize minor label variations like 'Artikel 23' / 'Art.23' -> 'art. 23'."""
    text = re.sub(r"\s+", " ", section).strip().casefold()
    text = re.sub(r"^artikel\s+", "art. ", text)
    text = re.sub(r"^art(?:\.\s*|\s+)", "art. ", text)
    text = re.sub(r"^§\s*", "§ ", text)
    return text


def _normalize_text(text: str) -> str:
    """Collapse spaces, casefold, and drop thousands separators (10.000.000 == 10 000 000).

    The English 10,000,000 counts too, but only with two commas: "1,400" could be a decimal.
    """
    text = re.sub(r"\s+", " ", text).strip().casefold()
    text = re.sub(r"(?<!\d)\d{1,3}(?:,\d{3}){2,}(?!\d)", lambda m: m[0].replace(",", ""), text)
    return re.sub(r"(?<=\d)[. ](?=\d{3}(?:[. ]\d{3})*(?!\d))", "", text)


def _cuts_token(text: str, i: int) -> bool:
    """True when cutting at i splits a word (un|zulässig, nicht-|öffentlich) or number (1,|4)."""
    around = f"{text[max(i - 2, 0) : i]}|{text[i : i + 2]}"
    return bool(re.search(r"\w-?\|-?\w|\d[.,/]\|\d|\d\|[.,/]\d", around))


def _has_token(haystack: str, needle: str) -> bool:
    """True when needle appears in haystack without cutting into a surrounding word or number."""
    if not needle:
        return False
    pos = 0
    while (idx := haystack.find(needle, pos)) >= 0:
        end = idx + len(needle)
        if not _cuts_token(haystack, idx) and not _cuts_token(haystack, end):
            return True
        pos = idx + 1
    return False


def matches_expected(doc_id: str, section: str, expected: Sequence[ExpectedSource]) -> bool:
    norm = normalize_section(section)
    return any(ref.doc_id == doc_id and normalize_section(ref.section) == norm for ref in expected)


def contains_all_facts(
    answer: Answer, must_contain: Sequence[str], *, include_quotes: bool = True
) -> bool:
    """Every fact has to be there. "72 Stunden|72 hours" is one fact, in German or in English."""
    if answer.status != "answered" or not must_contain:
        return False
    parts = [answer.text, *(c.quote for c in answer.citations)] if include_quotes else [answer.text]
    haystack = _normalize_text(" ".join(parts))
    return all(
        any(_has_token(haystack, _normalize_text(form)) for form in fact.split("|"))
        for fact in must_contain
    )


def load_questions(
    pack: str,
    split: Literal["dev", "test"],
    evals_dir: Path = EVALS_DIR,
    filename: str = "questions.jsonl",
) -> list[Question]:
    path = evals_dir / pack / filename
    lines = path.read_text(encoding="utf-8").splitlines()
    questions = [Question.model_validate_json(line) for line in lines if line.strip()]
    return [q for q in questions if q.split == split]


def score_question(
    question: Question,
    hits: Sequence[Hit],
    answer: Answer,
    *,
    trace: TraceEntry | None = None,
) -> QuestionResult:
    top5 = list(hits[:5])
    retrieved = [ExpectedSource(doc_id=h.passage.doc_id, section=h.passage.section) for h in top5]

    if question.answerable:
        hit_at_1 = bool(top5) and matches_expected(
            top5[0].passage.doc_id, top5[0].passage.section, question.expect
        )
        if question.kind == "multi_law":
            hit_at_5 = all(
                any(matches_expected(h.passage.doc_id, h.passage.section, [ref]) for h in top5)
                for ref in question.expect
            )
            right_source = answer.status == "answered" and all(
                any(matches_expected(c.doc_id, c.section, [ref]) for c in answer.citations)
                for ref in question.expect
            )
        else:
            hit_at_5 = any(
                matches_expected(h.passage.doc_id, h.passage.section, question.expect) for h in top5
            )
            right_source = answer.status == "answered" and any(
                matches_expected(c.doc_id, c.section, question.expect) for c in answer.citations
            )
        facts_in_answer = contains_all_facts(answer, question.must_contain, include_quotes=False)
        facts = contains_all_facts(answer, question.must_contain, include_quotes=True)
        correct_not_found = None
        wrong_not_found = answer.status == "not_found"
    else:
        hit_at_1 = None
        hit_at_5 = None
        right_source = None
        facts_in_answer = None
        facts = None
        correct_not_found = answer.status == "not_found"
        wrong_not_found = None

    return QuestionResult(
        id=question.id,
        split=question.split,
        kind=question.kind,
        question=question.question,
        expect=question.expect,
        must_contain=question.must_contain,
        retrieved=retrieved,
        status=answer.status,
        answer=answer.text,
        citations=answer.citations,
        seconds=answer.seconds,
        hit_at_1=hit_at_1,
        hit_at_5=hit_at_5,
        right_source=right_source,
        facts_in_answer=facts_in_answer,
        facts=facts,
        correct_not_found=correct_not_found,
        wrong_not_found=wrong_not_found,
        trace=trace,
    )


def summarize(results: Sequence[QuestionResult]) -> Summary:
    answerable = [r for r in results if r.wrong_not_found is not None]
    unanswerable = [r for r in results if r.correct_not_found is not None]
    times = [r.seconds for r in results]

    return Summary(
        total_questions=len(results),
        answerable=len(answerable),
        unanswerable=len(unanswerable),
        hit_at_1=CountRate.of(sum(bool(r.hit_at_1) for r in answerable), len(answerable)),
        hit_at_5=CountRate.of(sum(bool(r.hit_at_5) for r in answerable), len(answerable)),
        right_source=CountRate.of(sum(bool(r.right_source) for r in answerable), len(answerable)),
        facts_in_answer=CountRate.of(
            sum(bool(r.facts_in_answer) for r in answerable), len(answerable)
        ),
        facts=CountRate.of(sum(bool(r.facts) for r in answerable), len(answerable)),
        correct_not_found=CountRate.of(
            sum(bool(r.correct_not_found) for r in unanswerable), len(unanswerable)
        ),
        wrong_not_found=CountRate.of(
            sum(bool(r.wrong_not_found) for r in answerable), len(answerable)
        ),
        median_seconds=statistics.median(times) if times else 0.0,
        max_seconds=max(times) if times else 0.0,
    )


def current_git_commit(cwd: Path = ROOT) -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        if not sha:
            return "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def evaluate(
    pack: str,
    split: Literal["dev", "test"],
    questions: Sequence[Question],
    searcher: Searcher,
    answerer: Answerer,
    *,
    searcher_name: str | None = None,
    answerer_name: str | None = None,
    model: str | None = None,
    embed_model: str | None = None,
    k: int = 5,
    git_commit: str | None = None,
    questions_file: str = "questions.jsonl",
) -> EvalRun:
    results: list[QuestionResult] = []
    seen_model = model
    for q in questions:
        hits = searcher.search(q.question, k=k)
        if hasattr(answerer, "last_trace"):
            answerer.last_trace = None
        answer = answerer.ask(q.question, model=model)
        trace = getattr(answerer, "last_trace", None)
        if seen_model is None:
            seen_model = answer.model
        results.append(score_question(q, hits, answer, trace=trace))

    return EvalRun(
        pack=pack,
        split=split,
        questions_file=questions_file,
        timestamp=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=git_commit if git_commit is not None else current_git_commit(),
        searcher=searcher_name or type(searcher).__name__,
        answerer=answerer_name or type(answerer).__name__,
        chat_model=seen_model or (answerer_name or type(answerer).__name__),
        embed_model=embed_model,
        summary=summarize(results),
        results=results,
    )


def write_result(run: EvalRun, results_dir: Path = RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = re.sub(r"[^0-9A-Za-z]+", "", run.timestamp)
    tag = re.sub(r"[^0-9A-Za-z._-]+", "-", run.chat_model).strip("-") or "run"
    base = f"{stamp}_{run.pack}_{run.split}_{tag}"
    path = results_dir / f"{base}.json"
    suffix = 2
    while path.exists():
        path = results_dir / f"{base}_{suffix}.json"
        suffix += 1
    path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def format_report(run: EvalRun) -> str:
    s = run.summary
    embed_part = f" | embed={run.embed_model}" if run.embed_model else ""
    rows = [
        f"Eval: {run.pack} {run.questions_file} ({run.split}) | chat={run.chat_model}"
        f"{embed_part} | searcher={run.searcher} | answerer={run.answerer} "
        f"| commit={run.git_commit}",
        f"  hit@1                  {s.hit_at_1.display()}",
        f"  hit@5                  {s.hit_at_5.display()}",
        f"  right source           {s.right_source.display()}",
        f"  facts (answer)         {s.facts_in_answer.display()}",
        f"  facts (answer+quotes)  {s.facts.display()}",
        f"  correct not_found      {s.correct_not_found.display()}",
        f"  wrong not_found        {s.wrong_not_found.display()}",
        f"  seconds                median {s.median_seconds:.2f}s | slowest {s.max_seconds:.2f}s",
    ]
    return "\n".join(rows)
