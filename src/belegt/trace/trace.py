"""Record step times, tokens, retries and refusal reasons — never questions or answers."""

import os
import statistics
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ..models import UnavailableReason

if TYPE_CHECKING:
    from ..evals.scorer import EvalRun, QuestionResult

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRACE_FILE = ROOT / "data" / "traces.jsonl"

RefusalReason = Literal[
    "invalid_json",
    "bad_quote",
    "unproven_number",
    "no_quote",
    "empty_answer",
]


class TraceEntry(BaseModel):
    """Numbers and fixed codes for one answer. Extra text fields are forbidden."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str
    model: str
    status: Literal["answered", "not_found", "error"]  # error: the model call failed
    error: UnavailableReason | None = None  # why it failed, as a code. Never the message
    search_seconds: float
    model_seconds: float
    total_seconds: float
    tokens_in: int | None = None
    tokens_out: int | None = None
    tries: int
    refusals: list[RefusalReason] = []
    searches: int = 1  # how often the agent searched. Only the count, never what


class TraceSummary(BaseModel):
    total_answers: int
    answered: int
    not_found: int
    errors: int = 0
    error_counts: dict[str, int] = {}
    models: dict[str, int]
    median_search_seconds: float
    max_search_seconds: float
    median_model_seconds: float
    max_model_seconds: float
    median_total_seconds: float
    max_total_seconds: float
    token_samples: int
    median_tokens_in: float | None
    mean_tokens_in: float | None
    median_tokens_out: float | None
    mean_tokens_out: float | None
    median_total_tokens: float | None
    mean_total_tokens: float | None
    total_tokens_in: int | None
    total_tokens_out: int | None
    total_tokens: int | None
    second_tries: int
    second_try_rate: float
    refusal_counts: dict[str, int]


class EvalCostSummary(BaseModel):
    pack: str
    split: str
    chat_model: str
    searcher: str
    git_commit: str
    total_questions: int
    right_answers: int
    total_seconds: float
    seconds_per_right_answer: float | None
    total_tokens_in: int | None
    total_tokens_out: int | None
    total_tokens: int | None
    tokens_in_per_right_answer: float | None
    tokens_out_per_right_answer: float | None
    tokens_per_right_answer: float | None
    trace_summary: TraceSummary | None


def trace_file_from_env(env: Mapping[str, str] = os.environ) -> Path | None:
    raw = env.get("BELEGT_TRACE_FILE")
    if raw is None:
        return DEFAULT_TRACE_FILE
    cleaned = raw.strip()
    return Path(cleaned) if cleaned else None


def append_trace(entry: TraceEntry, path: Path = DEFAULT_TRACE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")


def load_traces_with_skipped(path: Path = DEFAULT_TRACE_FILE) -> tuple[list[TraceEntry], int]:
    """Read valid trace entries from JSONL, skipping half-written or corrupt lines."""
    if not path.exists():
        return [], 0
    entries: list[TraceEntry] = []
    skipped = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            entries.append(TraceEntry.model_validate_json(line))
        except (ValidationError, ValueError):
            skipped += 1
    return entries, skipped


def load_traces(path: Path = DEFAULT_TRACE_FILE) -> list[TraceEntry]:
    entries, _ = load_traces_with_skipped(path)
    return entries


def summarize_traces(entries: Sequence[TraceEntry]) -> TraceSummary:
    if not entries:
        return TraceSummary(
            total_answers=0,
            answered=0,
            not_found=0,
            models={},
            median_search_seconds=0.0,
            max_search_seconds=0.0,
            median_model_seconds=0.0,
            max_model_seconds=0.0,
            median_total_seconds=0.0,
            max_total_seconds=0.0,
            token_samples=0,
            median_tokens_in=None,
            mean_tokens_in=None,
            median_tokens_out=None,
            mean_tokens_out=None,
            median_total_tokens=None,
            mean_total_tokens=None,
            total_tokens_in=None,
            total_tokens_out=None,
            total_tokens=None,
            second_tries=0,
            second_try_rate=0.0,
            refusal_counts={},
        )

    search_times = [e.search_seconds for e in entries]
    model_times = [e.model_seconds for e in entries]
    total_times = [e.total_seconds for e in entries]

    with_tokens = [e for e in entries if e.tokens_in is not None and e.tokens_out is not None]
    if with_tokens:
        ins = [e.tokens_in for e in with_tokens if e.tokens_in is not None]
        outs = [e.tokens_out for e in with_tokens if e.tokens_out is not None]
        totals = [i + o for i, o in zip(ins, outs, strict=True)]
        median_in = statistics.median(ins)
        mean_in = statistics.fmean(ins)
        median_out = statistics.median(outs)
        mean_out = statistics.fmean(outs)
        median_tot = statistics.median(totals)
        mean_tot = statistics.fmean(totals)
        sum_in = sum(ins)
        sum_out = sum(outs)
        sum_tot = sum(totals)
    else:
        median_in = mean_in = median_out = mean_out = median_tot = mean_tot = None
        sum_in = sum_out = sum_tot = None

    second_tries = sum(e.tries >= 2 for e in entries)
    refusals = Counter(reason for e in entries for reason in e.refusals)
    models = Counter(e.model for e in entries)
    errors = Counter(e.error or "unavailable" for e in entries if e.status == "error")

    return TraceSummary(
        total_answers=len(entries),
        answered=sum(e.status == "answered" for e in entries),
        not_found=sum(e.status == "not_found" for e in entries),
        errors=sum(errors.values()),
        error_counts=dict(errors.most_common()),
        models=dict(models.most_common()),
        median_search_seconds=statistics.median(search_times),
        max_search_seconds=max(search_times),
        median_model_seconds=statistics.median(model_times),
        max_model_seconds=max(model_times),
        median_total_seconds=statistics.median(total_times),
        max_total_seconds=max(total_times),
        token_samples=len(with_tokens),
        median_tokens_in=median_in,
        mean_tokens_in=mean_in,
        median_tokens_out=median_out,
        mean_tokens_out=mean_out,
        median_total_tokens=median_tot,
        mean_total_tokens=mean_tot,
        total_tokens_in=sum_in,
        total_tokens_out=sum_out,
        total_tokens=sum_tot,
        second_tries=second_tries,
        second_try_rate=second_tries / len(entries),
        refusal_counts=dict(refusals.most_common()),
    )


def _is_right_answer(result: "QuestionResult") -> bool:
    if result.kind == "not_found":
        return bool(result.correct_not_found)
    return bool(result.right_source) and bool(result.facts)


def summarize_eval_run(run: "EvalRun") -> EvalCostSummary:
    total_q = len(run.results)
    right = sum(_is_right_answer(r) for r in run.results)
    traces = [r.trace for r in run.results if r.trace is not None]
    trace_summary = summarize_traces(traces) if traces else None

    if len(traces) == total_q and total_q > 0:
        total_seconds = sum(t.total_seconds for t in traces)
    else:
        total_seconds = sum(r.seconds for r in run.results)

    sec_per_right = (total_seconds / right) if right else None

    if trace_summary is not None and trace_summary.token_samples == total_q and total_q > 0:
        tot_in = trace_summary.total_tokens_in
        tot_out = trace_summary.total_tokens_out
        tot = trace_summary.total_tokens
    else:
        tot_in = tot_out = tot = None

    in_per_right = (tot_in / right) if (right and tot_in is not None) else None
    out_per_right = (tot_out / right) if (right and tot_out is not None) else None
    tot_per_right = (tot / right) if (right and tot is not None) else None

    return EvalCostSummary(
        pack=run.pack,
        split=run.split,
        chat_model=run.chat_model,
        searcher=run.searcher,
        git_commit=run.git_commit,
        total_questions=total_q,
        right_answers=right,
        total_seconds=total_seconds,
        seconds_per_right_answer=sec_per_right,
        total_tokens_in=tot_in,
        total_tokens_out=tot_out,
        total_tokens=tot,
        tokens_in_per_right_answer=in_per_right,
        tokens_out_per_right_answer=out_per_right,
        tokens_per_right_answer=tot_per_right,
        trace_summary=trace_summary,
    )


BASELINE = "baseline"  # the word-matching baseline: no model, so nothing to pay


def money_line(models: Iterable[str], free: Collection[str]) -> str:
    """0 only if every model is known to be free. Otherwise no price: we have none with a source.

    free: the chat models with paid = false in models.toml.
    """
    unknown = sorted(set(models) - {BASELINE, *free})
    if not unknown:
        return (
            "  API money cost         0: every model here is free (paid = false, or the baseline)"
        )
    return (
        f"  API money cost         no price for {', '.join(unknown)}: paid or not in models.toml, "
        "and a price needs its source and date"
    )


def _failures(summary: TraceSummary) -> str:
    if not summary.errors:
        return "none"
    codes = ", ".join(f"{k}: {v}" for k, v in summary.error_counts.items())
    return f"{summary.errors} of {summary.total_answers} ({codes})"


def format_trace_report(
    summary: TraceSummary,
    source_label: str = "local traces",
    *,
    skipped_lines: int = 0,
    free: Collection[str] = (),
) -> str:
    if summary.total_answers == 0:
        msg = f"Trace summary ({source_label}): no answers recorded yet."
        if skipped_lines:
            msg += f" (skipped {skipped_lines} unreadable line(s))"
        return msg

    models_part = ", ".join(f"{name}: {n}" for name, n in summary.models.items())
    if summary.median_total_tokens is not None and summary.mean_total_tokens is not None:
        tok_line = (
            f"  tokens / answer        median {summary.median_total_tokens:.0f} "
            f"(in {summary.median_tokens_in:.0f}, out {summary.median_tokens_out:.0f}) | "
            f"mean {summary.mean_total_tokens:.0f} "
            f"(in {summary.mean_tokens_in:.0f}, out {summary.mean_tokens_out:.0f})"
        )
    else:
        tok_line = "  tokens / answer        not reported by model"

    reasons = (
        ", ".join(f"{k}: {v}" for k, v in summary.refusal_counts.items())
        if summary.refusal_counts
        else "none"
    )
    pct = summary.second_try_rate * 100
    rows = [
        f"Trace summary ({source_label}) | answers={summary.total_answers} "
        f"(answered={summary.answered}, not_found={summary.not_found}, "
        f"error={summary.errors}) | models: {models_part}",
        f"  search                 median {summary.median_search_seconds:.2f}s | "
        f"slowest {summary.max_search_seconds:.2f}s",
        f"  model                  median {summary.median_model_seconds:.2f}s | "
        f"slowest {summary.max_model_seconds:.2f}s",
        f"  total                  median {summary.median_total_seconds:.2f}s | "
        f"slowest {summary.max_total_seconds:.2f}s",
        tok_line,
        f"  second tries           {summary.second_tries} of {summary.total_answers} ({pct:.1f}%)",
        f"  refusal reasons        {reasons}",
        f"  failed model calls     {_failures(summary)}",
        money_line(summary.models, free),
    ]
    if skipped_lines:
        rows.append(f"  skipped lines          {skipped_lines} unreadable line(s) ignored")
    return "\n".join(rows)


def format_eval_cost_report(
    cost: EvalCostSummary, source_label: str | None = None, *, free: Collection[str] = ()
) -> str:
    header = (
        f"Cost per right answer | {cost.pack} ({cost.split}) | model={cost.chat_model} "
        f"| searcher={cost.searcher} | commit={cost.git_commit}"
    )
    if source_label:
        header += f" | file={source_label}"

    pct = (cost.right_answers / cost.total_questions * 100) if cost.total_questions else 0.0
    sec_str = (
        f"{cost.seconds_per_right_answer:.2f}s (total {cost.total_seconds:.2f}s)"
        if cost.seconds_per_right_answer is not None
        else f"n/a (0 right answers; total {cost.total_seconds:.2f}s)"
    )
    if cost.tokens_per_right_answer is not None:
        tok_str = (
            f"{cost.tokens_per_right_answer:.0f} "
            f"(in {cost.tokens_in_per_right_answer:.0f}, "
            f"out {cost.tokens_out_per_right_answer:.0f}; "
            f"total {cost.total_tokens})"
        )
    elif cost.total_tokens is not None:
        tok_str = f"n/a (0 right answers; total {cost.total_tokens})"
    else:
        tok_str = "not recorded in this run"

    rows = [
        header,
        f"  right answers          {cost.right_answers} of {cost.total_questions} ({pct:.1f}%) "
        "[answerable: right source + facts in answer or quotes; unanswerable: correct not_found]",
        f"  seconds / right ans    {sec_str}",
        f"  tokens / right ans     {tok_str}",
    ]
    if cost.trace_summary is not None:
        ts = cost.trace_summary
        reasons = (
            ", ".join(f"{k}: {v}" for k, v in ts.refusal_counts.items())
            if ts.refusal_counts
            else "none"
        )
        rows.extend(
            [
                f"  search                 median {ts.median_search_seconds:.2f}s | "
                f"slowest {ts.max_search_seconds:.2f}s",
                f"  model                  median {ts.median_model_seconds:.2f}s | "
                f"slowest {ts.max_model_seconds:.2f}s",
                f"  second tries           {ts.second_tries} of {ts.total_answers} "
                f"({ts.second_try_rate * 100:.1f}%) | refusals: {reasons}",
                f"  failed model calls     {_failures(ts)}",
            ]
        )
    models = {cost.chat_model, *(cost.trace_summary.models if cost.trace_summary else ())}
    rows.append(money_line(models, free))
    return "\n".join(rows)
