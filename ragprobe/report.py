"""Summarize a baseline and write its raw results and Markdown report."""

import json
import math
from pathlib import Path
from statistics import median

from ragprobe.checks import CHECK_NAMES


def summarize(results: list[dict]) -> dict:
    checks = {
        name: {"passed": 0, "failed": 0, "skipped": 0} for name in CHECK_NAMES
    }
    for result in results:
        for name in CHECK_NAMES:
            checks[name][result["checks"][name]] += 1

    times = sorted(
        result["latency_seconds"]
        for result in results
        if result["latency_seconds"] is not None
    )
    return {
        "cases": len(results),
        "errors": sum(result["error"] is not None for result in results),
        "http_200": checks["status"]["passed"],
        "median_seconds": median(times) if times else None,
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "checks": checks,
    }


def format_seconds(seconds: float | None) -> str:
    return f"{seconds:.2f} s" if seconds is not None else "skipped"


def render_report(run: dict, summary: dict) -> str:
    lines = [
        f"# {run['name']}",
        "",
        f"Target `{run['base_url']}` · Split `{run['split']}` · Repeats {run['repeats']}",
        "",
        f"- Cases run — {summary['cases']}",
        f"- HTTP 200 — {summary['http_200']}",
        f"- Request or response errors — {summary['errors']}",
        f"- Median question latency — {format_seconds(summary['median_seconds'])}",
        f"- P95 question latency — {format_seconds(summary['p95_seconds'])}",
        "",
        "Latency covers each final question, including retries and retry waits. Setup calls are recorded separately in `results.json`.",
        "",
        "Answer correctness was skipped because LLM scoring was disabled.",
        "Answer format checks only that `result.content` is non-empty text. "
        "Contexts and sources checks validate returned fields. Missing optional fields are skipped.",
        "",
        "## Rule results",
        "",
        "| Check | Passed | Failed | Skipped |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, counts in summary["checks"].items():
        lines.append(f"| {name} | {counts['passed']} | {counts['failed']} | {counts['skipped']} |")

    lines += [
        "",
        "## Individual cases",
        "",
        "| Case | Repeat | HTTP | Latency | Route | Contexts | Sources | Correctness |",
        "| --- | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for result in run["results"]:
        outcomes = result["checks"]
        status = result["status_code"] if result["status_code"] is not None else "unavailable"
        lines.append(
            f"| {result['case_id']} | {result['repeat']} | {status} | "
            f"{format_seconds(result['latency_seconds'])} | {outcomes['route']} | "
            f"{outcomes['contexts']} | {outcomes['sources']} | {outcomes['correctness']} |"
        )

    if run.get("error"):
        lines += ["", f"Run error — {run['error']}"]

    errors = [result for result in run["results"] if result["error"] is not None]
    if errors:
        lines += ["", "## Errors", ""]
        lines.extend(
            f"- {result['case_id']} (repeat {result['repeat']}) — {result['error']}"
            for result in errors
        )
    return "\n".join(lines) + "\n"


def write_run(directory: Path, run: dict) -> dict:
    (directory / "results.json").write_text(
        json.dumps(run, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary = summarize(run["results"])
    (directory / "report.md").write_text(render_report(run, summary), encoding="utf-8")
    return summary
