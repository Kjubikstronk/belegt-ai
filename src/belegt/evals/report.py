"""Generate docs/results.md strictly from saved evals/results/*.json files.

uv run python -m belegt.evals.report --notes evals/eu-recht/report_notes.toml --out docs/results.md
"""

import argparse
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from ..trace import summarize_eval_run
from .scorer import RESULTS_DIR, CountRate, EvalRun

DEFAULT_MODEL_SIZES: dict[str, str] = {
    "baseline": "0 (word match)",
    "qwen-4b": "4.2B (3.3 GB Q4_K_M)",
    "qwen-2b": "1.9B (2.7 GB Q8_0)",
    "gemma-e2b": "4.6B / E2B (4.6 GB Q4_K_M)",
}

DEFAULT_EMBED_SIZES: dict[str, str] = {
    "bge-m3": "0.57B (1.2 GB F16)",
    "qwen-embed": "0.60B (0.6 GB Q8_0)",
}


class AblationEntry(BaseModel):
    label: str
    run_file: str


class MistakeNote(BaseModel):
    question_id: str
    run_file: str
    why: str


class ReportNotes(BaseModel):
    title: str
    hardware: str
    runs: list[str]
    ablations: list[AblationEntry] = []
    ablation_note: str = ""
    mistakes: list[MistakeNote] = []
    recommendation: str
    limits: list[str]
    model_sizes: dict[str, str] = {}
    embed_sizes: dict[str, str] = {}


def load_report_notes(path: Path) -> ReportNotes:
    with path.open("rb") as f:
        return ReportNotes.model_validate(tomllib.load(f))


def _load_run(filename: str, results_dir: Path, *, allow_dirty: bool) -> EvalRun:
    path = results_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Result file not found: {path}")
    run = EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
    if not allow_dirty and run.git_commit.endswith("-dirty"):
        raise ValueError(f"{filename} has dirty git commit {run.git_commit!r}; rerun cleanly")
    return run


def _fmt_rate(cr: CountRate) -> str:
    return f"{cr.count}/{cr.total} ({cr.rate * 100:.0f}%)"


def _run_table(
    rows: Sequence[tuple[str, str, EvalRun]],
    sizes: dict[str, str],
    embed_sizes: dict[str, str],
    *,
    label_col: str | None = None,
) -> list[str]:
    prefix_head = f"| {label_col} " if label_col else ""
    prefix_sep = "|---" if label_col else ""
    lines = [
        f"{prefix_head}| Model | Size | Search | Embed | Hit@1 / @5 | Right source "
        "| Facts (ans / +quotes) | Correct `not_found` | Wrong `not_found` "
        "| Median / slowest | Cost / right ans | Run |",
        f"{prefix_sep}|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, filename, run in rows:
        s = run.summary
        cost = summarize_eval_run(run)
        if run.chat_model == "baseline" and run.embed_model:
            embed_sz = embed_sizes.get(run.embed_model, run.embed_model)
            size = f"0 chat + {embed_sz}"
        else:
            size = sizes.get(run.chat_model, "—")
        embed = run.embed_model or "—"
        hit_cell = f"{s.hit_at_1.count}/{s.hit_at_1.total} / {s.hit_at_5.count}/{s.hit_at_5.total}"
        facts_cell = f"{s.facts_in_answer.count}/{s.facts_in_answer.total} / {_fmt_rate(s.facts)}"
        sec_cell = f"{s.median_seconds:.2f}s / {s.max_seconds:.2f}s"
        if cost.seconds_per_right_answer is not None and cost.tokens_per_right_answer is not None:
            cost_cell = (
                f"{cost.seconds_per_right_answer:.2f}s, {cost.tokens_per_right_answer:.0f} tok"
            )
        elif cost.seconds_per_right_answer is not None:
            cost_cell = f"{cost.seconds_per_right_answer:.2f}s"
        else:
            cost_cell = "n/a"
        run_link = f"[`{run.git_commit}`](../evals/results/{filename})"
        prefix = f"| {label} " if label_col else ""
        lines.append(
            f"{prefix}| `{run.chat_model}` | {size} | {run.searcher} | {embed} | {hit_cell} "
            f"| {_fmt_rate(s.right_source)} | {facts_cell} "
            f"| {_fmt_rate(s.correct_not_found)} | {_fmt_rate(s.wrong_not_found)} "
            f"| {sec_cell} | {cost_cell} | {run_link} |"
        )
    return lines


def render_results_markdown(
    notes: ReportNotes,
    *,
    results_dir: Path = RESULTS_DIR,
    allow_dirty: bool = False,
) -> str:
    if not notes.runs:
        raise ValueError("ReportNotes.runs must contain at least one result file")

    loaded_runs: dict[str, EvalRun] = {}
    main_rows: list[tuple[str, str, EvalRun]] = []
    for filename in notes.runs:
        run = _load_run(filename, results_dir, allow_dirty=allow_dirty)
        loaded_runs[filename] = run
        main_rows.append((run.chat_model, filename, run))

    packs = {run.pack for _, _, run in main_rows}
    splits = {run.split for _, _, run in main_rows}
    if len(packs) != 1:
        raise ValueError(f"Main table mixes packs: {sorted(packs)}")
    if len(splits) != 1:
        raise ValueError(f"Main table mixes splits: {sorted(splits)}")

    pack = next(iter(packs))
    split = next(iter(splits))
    sizes = DEFAULT_MODEL_SIZES | notes.model_sizes
    embed_sizes = DEFAULT_EMBED_SIZES | notes.embed_sizes

    out: list[str] = [
        f"# {notes.title}",
        "",
        f"*Generated from `evals/results/` ({pack}, `{split}` split). "
        "The tables are computed from the linked JSON run files; free local models have "
        "0 API money cost. The notes name the run each number comes from.*",
        "",
        "## Hardware",
        "",
        notes.hardware,
        "",
        f"## Comparison (`{split}` split)",
        "",
        *_run_table(main_rows, sizes, embed_sizes),
        "",
    ]

    if notes.ablations:
        ablation_rows: list[tuple[str, str, EvalRun]] = []
        for entry in notes.ablations:
            run = loaded_runs.get(entry.run_file) or _load_run(
                entry.run_file, results_dir, allow_dirty=allow_dirty
            )
            loaded_runs[entry.run_file] = run
            ablation_rows.append((entry.label, entry.run_file, run))
        out.extend(
            [
                "## `dev` ablations",
                "",
                *_run_table(ablation_rows, sizes, embed_sizes, label_col="Setting"),
                "",
            ]
        )
        if notes.ablation_note.strip():
            out.extend([notes.ablation_note.strip(), ""])

    if notes.mistakes:
        out.extend(["## Most interesting mistakes", ""])
        for item in notes.mistakes:
            run = loaded_runs.get(item.run_file) or _load_run(
                item.run_file, results_dir, allow_dirty=allow_dirty
            )
            match = next((r for r in run.results if r.id == item.question_id), None)
            if match is None:
                raise ValueError(
                    f"Mistake note references {item.question_id!r}, which is not in {item.run_file}"
                )
            out.append(
                f"- **`{item.question_id}`** (`{run.chat_model}`, "
                f"[run](../evals/results/{item.run_file})): {item.why}"
            )
        out.append("")

    out.extend(
        [
            "## Recommendation",
            "",
            notes.recommendation,
            "",
            "## What these questions cannot tell us",
            "",
            *[f"- {limit}" for limit in notes.limits],
            "",
        ]
    )
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m belegt.evals.report",
        description="Generate a Markdown comparison report from saved evals/results/*.json files.",
    )
    parser.add_argument("--notes", type=Path, required=True, help="TOML file with report notes.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory holding eval result JSON files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output Markdown path (defaults to stdout).",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow -dirty git commit runs (off by default).",
    )
    args = parser.parse_args(argv)

    notes = load_report_notes(args.notes)
    markdown = render_results_markdown(
        notes, results_dir=args.results_dir, allow_dirty=args.allow_dirty
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8", newline="\n")
        print(f"Wrote {args.out}")
    else:
        sys.stdout.write(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
