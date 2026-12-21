"""Show timing, tokens, retries and cost per right answer.

uv run python -m belegt.trace
uv run python -m belegt.trace --trace-file data/traces.jsonl
uv run python -m belegt.trace --eval evals/results/<run>.json
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ..evals.scorer import RESULTS_DIR, EvalRun
from ..models import ModelRegistry
from .trace import (
    DEFAULT_TRACE_FILE,
    format_eval_cost_report,
    format_trace_report,
    load_traces_with_skipped,
    summarize_eval_run,
    summarize_traces,
    trace_file_from_env,
)


def _default_eval_files(results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Newest traced eval result file, or newest eval result file if none have traces yet."""
    if not results_dir.exists():
        return []
    candidates = sorted(results_dir.glob("*.json"), reverse=True)
    if not candidates:
        return []
    for path in candidates:
        try:
            run = EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if any(r.trace is not None for r in run.results):
            return [path]
    return [candidates[0]]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m belegt.trace",
        description="Summarize local answer traces and cost per right answer from evals/results/.",
    )
    parser.add_argument(
        "--trace-file",
        type=Path,
        default=trace_file_from_env() or DEFAULT_TRACE_FILE,
        help=(
            "Path to the local JSONL trace file (default: BELEGT_TRACE_FILE or data/traces.jsonl)."
        ),
    )
    parser.add_argument(
        "--eval",
        dest="eval_files",
        type=Path,
        action="append",
        help="Eval result JSON file(s) from evals/results/. Defaults to the newest traced run.",
    )
    args = parser.parse_args(argv)
    # Only a model that models.toml marks as free may show 0 as its money cost.
    free = {name for name, config in ModelRegistry().chat_models.items() if not config.paid}

    entries, skipped = load_traces_with_skipped(args.trace_file)
    if entries:
        print(
            format_trace_report(
                summarize_traces(entries),
                source_label=str(args.trace_file),
                skipped_lines=skipped,
                free=free,
            )
        )
    elif skipped:
        print(f"No valid local traces in {args.trace_file} (skipped {skipped} unreadable line(s)).")
    else:
        print(f"No local traces yet in {args.trace_file}.")

    eval_paths = args.eval_files if args.eval_files is not None else _default_eval_files()
    for path in eval_paths:
        if not path.exists():
            print(f"Eval result file not found: {path}", file=sys.stderr)
            return 1
        run = EvalRun.model_validate_json(path.read_text(encoding="utf-8"))
        print()
        print(format_eval_cost_report(summarize_eval_run(run), source_label=path.name, free=free))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
