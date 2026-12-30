"""Run the configured RAG cases against the target API."""

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import httpx
import yaml

from ragprobe.checks import CHECK_NAMES, answer_content, check_response
from ragprobe.client import RagClient
from ragprobe.report import format_seconds, write_results, write_run


@dataclass
class QueryReply:
    status_code: int | None
    payload: dict
    latency_seconds: float
    error: str | None = None


def request_answer(client: RagClient, question: str, session_id: str) -> QueryReply:
    start = perf_counter()
    try:
        response = client.query(question, session_id)
    except httpx.RequestError as exc:
        return QueryReply(None, {}, perf_counter() - start, type(exc).__name__)

    latency = perf_counter() - start
    if response.status_code != 200:
        return QueryReply(response.status_code, {}, latency, f"HTTP {response.status_code}")

    try:
        payload = response.json()
    except ValueError:
        return QueryReply(200, {}, latency, "Response body is not JSON")
    if not isinstance(payload, dict):
        return QueryReply(200, {}, latency, "Expected a JSON response object")

    error = None if answer_content(payload) else "Missing non-empty text in result.content"
    return QueryReply(200, payload, latency, error)


def run_case(client: RagClient, case: dict, repeat: int, delay: float) -> dict:
    session_id = f"rag-probe-{uuid4()}"
    record = {
        "case_id": case["id"],
        "split": case["split"],
        "repeat": repeat,
        "session_id": session_id,
        "question": case["question"],
        "reference": case.get("reference"),
        "expected_route": case.get("route"),
        "must_not_contain": case.get("must_not_contain", []),
        "setup": [],
    }
    for question in case.get("setup", []):
        setup = request_answer(client, question, session_id)
        record["setup"].append({
            "question": question,
            "answer": answer_content(setup.payload),
            "status_code": setup.status_code,
            "latency_seconds": setup.latency_seconds,
            "error": setup.error,
        })
        if setup.error is not None:
            return record | {
                "status_code": None,
                "answer": None,
                "route": None,
                "contexts": None,
                "sources": None,
                "latency_seconds": None,
                "error": f"Setup failed: {setup.error}",
                "checks": dict.fromkeys(CHECK_NAMES, "skipped"),
            }
        sleep(delay)

    reply = request_answer(client, case["question"], session_id)
    return record | {
        "status_code": reply.status_code,
        "answer": answer_content(reply.payload),
        "route": reply.payload.get("route"),
        "contexts": reply.payload.get("contexts"),
        "sources": reply.payload.get("sources"),
        "latency_seconds": reply.latency_seconds,
        "error": reply.error,
        "checks": check_response(reply.status_code, reply.payload, case),
    }


def load_cases(split: str) -> list[dict]:
    lines = Path("data/cases.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    selected = [case for case in cases if split == "all" or case["split"] == split]
    if not selected:
        raise ValueError(f"No cases for split {split!r}")
    return selected


def run_baseline(args: argparse.Namespace, judge=None) -> None:
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    cases = load_cases(args.split)
    repeats = config["repeats"]
    delay = config["delay_seconds"]
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(delay, (int, float)) or delay < 0:
        raise ValueError("delay_seconds must be non-negative")

    directory = Path("runs") / args.name
    if directory.exists():
        raise ValueError(f"{directory} already exists; choose a different run name")
    directory.mkdir(parents=True, exist_ok=False)

    data = {
        "name": args.name,
        "base_url": config["base_url"],
        "split": args.split,
        "repeats": repeats,
        "llm_scoring": "enabled" if judge else "skipped",
        "judge_model": judge.model if judge else None,
        "upload": None,
        "results": [],
    }
    try:
        with RagClient(config["base_url"], config["timeout_seconds"]) as client:
            if args.upload:
                document = config["document"]
                response = client.upload(Path(document["path"]), document["description"])
                data["upload"] = {"path": document["path"], "status_code": response.status_code}
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or payload.get("status") is not True:
                    raise ValueError("Document upload did not return status true")
                print(f"Uploaded {document['path']} (HTTP {response.status_code})", flush=True)
                sleep(delay)

            for repeat in range(1, repeats + 1):
                for case in cases:
                    if data["results"]:
                        sleep(delay)
                    result = run_case(client, case, repeat, delay)
                    data["results"].append(result)
                    print(
                        f"{result['case_id']} [{repeat}/{repeats}] "
                        f"HTTP {result['status_code']} · {format_seconds(result['latency_seconds'])}",
                        flush=True,
                    )
        if judge:
            write_results(directory, data)
            print("Saved raw responses. Starting Gemini and Ragas scoring.", flush=True)
            for result in data["results"]:
                judge.score(result)
                print(
                    f"{result['case_id']} scoring: correctness={result['checks']['correctness']}, "
                    f"faithfulness={result['ragas']['faithfulness']['status']}, "
                    f"context_recall={result['ragas']['context_recall']['status']}",
                    flush=True,
                )
    except (OSError, ValueError, httpx.HTTPError) as exc:
        data["error"] = str(exc)
        raise
    finally:
        summary = write_run(directory, data)

    print(
        f"{summary['cases']} cases, {summary['http_200']} HTTP 200, "
        f"{summary['errors']} request or response errors.",
        flush=True,
    )
    if judge:
        correctness = summary["checks"]["correctness"]
        print(
            f"Correctness: {correctness['passed']} passed, {correctness['failed']} failed, "
            f"{correctness['skipped']} skipped, {summary['judge_errors']} judge errors.",
            flush=True,
        )
    else:
        print("Correctness skipped.", flush=True)
    for name in ("route", "contexts", "sources"):
        print(f"{name}: {summary['checks'][name]['skipped']} skipped", flush=True)
    print(f"Saved {directory / 'results.json'}")
    print(f"Saved {directory / 'report.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run and report a baseline")
    run.add_argument("--name", required=True)
    run.add_argument("--upload", action="store_true")
    run.add_argument("--no-llm", action="store_true", help="Skip answer correctness judging")
    run.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name):
        parser.error("run name must start with a letter or digit and use only letters, digits, '.', '-' or '_'")
    try:
        if args.no_llm:
            run_baseline(args)
        else:
            try:
                from ragprobe.judge import GeminiJudge
            except ModuleNotFoundError as exc:
                raise ValueError("Install the scoring extra or use --no-llm") from exc
            with GeminiJudge.from_environment() as judge:
                run_baseline(args, judge)
    except (OSError, TypeError, KeyError, ValueError, yaml.YAMLError, httpx.HTTPError) as exc:
        parser.exit(1, f"run failed: {exc}\n")


if __name__ == "__main__":
    main()
