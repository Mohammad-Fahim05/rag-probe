"""Run the configured RAG cases against the target API."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter, sleep
from typing import Literal
from uuid import uuid4

import httpx
import yaml

from ragprobe.checks import CHECK_NAMES, answer_content, check_response
from ragprobe.client import RagClient
from ragprobe.report import (
    compare_runs, format_seconds, lock_scoring, read_run, runs_directory, valid_run_name, write_results, write_run,
)
from ragprobe.users import CASES, POLICY, simulated_cases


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


def run_case(client: RagClient, case: dict, repeat: int, delay: float, simulator=None) -> dict:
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
    if "persona" in case:
        record["persona"] = case["persona"]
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

    if simulator:
        question, simulation_error = simulator.follow_up(case, record["setup"])
        if simulation_error:
            record["simulation_error"] = simulation_error
        else:
            record["question"] = question

    reply = request_answer(client, record["question"], session_id)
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
    if split in {"simulation", "simulation-quick"}:
        return simulated_cases(quick=split == "simulation-quick")
    selected = [case for case in CASES if split == "all" or case["split"] == split]
    if not selected:
        raise ValueError(f"No cases for split {split!r}")
    return selected


def load_config() -> dict:
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def run_baseline(args: argparse.Namespace, judge=None, simulator=None) -> None:
    if not valid_run_name(args.name):
        raise ValueError("Use a run name starting with a letter or digit and containing only letters, digits, '.', '-' or '_'")
    config = load_config()
    cases = load_cases(args.split)
    repeats = config["simulation_repeats"] if args.split == "simulation" else config["repeats"]
    delay = config["delay_seconds"]
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(delay, (int, float)) or delay < 0:
        raise ValueError("delay_seconds must be non-negative")

    directory = runs_directory() / args.name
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
        "simulator_model": simulator.model if simulator else None,
        "upload": None,
        "results": [],
    }
    with lock_scoring(directory):
        try:
            with RagClient(
                config["base_url"], config["timeout_seconds"], minimum_retry_delay=delay,
            ) as client:
                if args.upload:
                    response = client.upload_policy(POLICY, config["document_description"])
                    data["upload"] = {"filename": "policy.txt", "status_code": response.status_code}
                    response.raise_for_status()
                    payload = response.json()
                    if not isinstance(payload, dict) or payload.get("status") is not True:
                        raise ValueError("Document upload did not return status true")
                    print(f"Uploaded bundled policy.txt (HTTP {response.status_code})", flush=True)
                    sleep(delay)

                for repeat in range(1, repeats + 1):
                    for case in cases:
                        if data["results"]:
                            sleep(delay)
                        result = run_case(client, case, repeat, delay, simulator)
                        data["results"].append(result)
                        print(
                            f"{result['case_id']} [{repeat}/{repeats}] "
                            f"HTTP {result['status_code']} · {format_seconds(result['latency_seconds'])}",
                            flush=True,
                        )
            if judge:
                score_run(directory, data, judge)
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


def score_run(directory: Path, data: dict, judge) -> None:
    from ragprobe.judge import DailyQuotaExceeded

    def checkpoint() -> None:
        write_results(directory, data)

    data["judge_model"] = judge.model
    data["llm_scoring"] = "enabled"
    data.pop("scoring_pause", None)
    checkpoint()
    print("Saved responses. Starting Gemini and Ragas scoring.", flush=True)
    for result in data["results"]:
        try:
            judge.score(result, checkpoint=checkpoint)
        except DailyQuotaExceeded as error:
            data["scoring_pause"] = str(error)
            print(error, flush=True)
            return
        print(
            f"{result['case_id']} scoring: correctness={result['checks']['correctness']}, "
            f"faithfulness={result['ragas']['faithfulness']['status']}, "
            f"context_recall={result['ragas']['context_recall']['status']}",
            flush=True,
        )


def score_saved_run(name: str) -> None:
    from ragprobe.judge import GeminiJudge

    if not valid_run_name(name):
        raise ValueError("Invalid run name")
    directory = runs_directory() / name
    with lock_scoring(directory):
        data = read_run(name)
        with GeminiJudge.from_environment(model=data.get("judge_model")) as judge:
            try:
                score_run(directory, data, judge)
            finally:
                write_run(directory, data)
    print(f"Saved {directory / 'report.md'}", flush=True)


def run_with_options(args: argparse.Namespace) -> None:
    simulate = getattr(args, "simulate", False)
    if simulate and args.split not in {"simulation", "simulation-quick"}:
        raise ValueError("Gemini follow-ups require a simulation suite")
    if args.no_llm and not simulate:
        run_baseline(args)
        return
    try:
        from ragprobe.judge import GeminiJudge
    except ModuleNotFoundError as exc:
        raise ValueError("Install the scoring extra or use rule checks only") from exc
    with GeminiJudge.from_environment() as judge:
        run_baseline(args, judge if not args.no_llm else None, judge if simulate else None)


def load_local(url: str, question: str | None = None) -> dict:
    try:
        target = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise ValueError("Invalid load-check URL") from exc
    if (
        target.scheme not in {"http", "https"}
        or target.host not in {"localhost", "127.0.0.1", "::1"}
        or target.username or target.password
    ):
        raise ValueError("Load checks require an HTTP(S) loopback URL")
    if target.host == "localhost":
        target = target.copy_with(host="127.0.0.1")

    counts = Counter()
    with httpx.Client(
        timeout=120 if question else 5, trust_env=False, follow_redirects=False
    ) as client:
        for _ in range(40):
            try:
                if question:
                    response = client.post(
                        target, json={"query": question, "session_id": f"rag-probe-load-{uuid4()}"}
                    )
                else:
                    response = client.get(target)
                counts[str(response.status_code)] += 1
            except httpx.RequestError as exc:
                counts[type(exc).__name__] += 1
    return {
        "url": str(target),
        "counts": dict(sorted(counts.items())),
        "rate_limit": "HTTP 429 observed." if counts["429"] else "No rate limit was observed in these 40 requests.",
    }


def create_api():
    from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
    from pydantic import BaseModel, Field

    app = FastAPI(title="rag-probe Evaluator API")
    jobs = {}
    lock = Lock()

    class ProbeInput(BaseModel):
        question: str = Field(min_length=1, max_length=2000)

    class RunInput(BaseModel):
        name: str = Field(min_length=1, max_length=80)
        split: Literal["dev", "holdout", "all", "simulation-quick", "simulation"] = "dev"
        upload: bool = False
        no_llm: bool = True
        simulate: bool = False

    @app.get("/")
    def health():
        return {"status": "ok", "service": "rag-probe"}

    @app.get("/target")
    def target_status():
        url = load_config()["base_url"].rstrip("/")
        try:
            with httpx.Client(timeout=3, trust_env=False) as client:
                online = client.get(f"{url}/").is_success
        except httpx.RequestError:
            online = False
        return {"base_url": url, "online": online}

    @app.post("/probe")
    def probe(request: ProbeInput):
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Enter a question")
        config = load_config()
        case = {"id": "live-probe", "split": "dev", "question": question}
        with RagClient(config["base_url"], config["timeout_seconds"]) as client:
            reply = run_case(client, case, 1, 0)
        return reply | {"request_url": config["base_url"].rstrip("/") + "/rag/query"}

    @app.get("/runs")
    def saved_runs():
        reports = runs_directory().glob("*/report.md")
        ordered = sorted(reports, key=lambda report: report.stat().st_mtime_ns, reverse=True)
        return [report.parent.name for report in ordered if valid_run_name(report.parent.name)]

    def find_run(name: str):
        try:
            return read_run(name)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, "Evaluation not found") from exc

    @app.get("/runs/{name}")
    def run_detail(name: str):
        run = find_run(name)
        try:
            report = (runs_directory() / name / "report.md").read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise HTTPException(404, "Evaluation report is still being written") from exc
        return {"run": run, "report": report}

    def finish_run(request):
        try:
            run_with_options(argparse.Namespace(**request.model_dump()))
            result = {"status": "completed"}
        except Exception as exc:
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            result = {"status": "failed", "error": f"Evaluation failed. {detail}"}
        with lock:
            jobs[request.name] = result

    @app.post("/runs", status_code=202)
    def start_run(request: RunInput, background: BackgroundTasks):
        if not valid_run_name(request.name):
            raise HTTPException(422, "Enter a run name using letters, digits, hyphens, dots or underscores")
        if request.simulate and request.split not in {"simulation", "simulation-quick"}:
            raise HTTPException(422, "Gemini follow-ups require a simulation suite")
        with lock:
            if any(job["status"] == "running" for job in jobs.values()):
                raise HTTPException(409, "An evaluation is already running")
            if (runs_directory() / request.name).exists():
                raise HTTPException(409, "A run with this name already exists")
            jobs[request.name] = {"status": "running"}
        background.add_task(finish_run, request)
        return {"name": request.name, "status": "running"}

    @app.get("/jobs/{name}")
    def job_status(name: str):
        with lock:
            if name not in jobs:
                raise HTTPException(404, "Evaluation job not found")
            return jobs[name]

    @app.get("/compare")
    def compare(first: str, second: str):
        return {"first": first, "second": second, **compare_runs(find_run(first), find_run(second))}

    @app.post("/load")
    def load_health(target: Literal["Evaluator", "Project 1"], request: Request):
        url = str(request.base_url) if target == "Evaluator" else load_config()["base_url"]
        try:
            return load_local(url.rstrip("/") + "/")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run and report a baseline")
    run.add_argument("--name", required=True)
    run.add_argument("--upload", action="store_true")
    run.add_argument("--no-llm", action="store_true", help="Skip answer correctness judging")
    run.add_argument("--split", choices=("dev", "holdout", "all", "simulation-quick", "simulation"), default="dev")
    run.add_argument("--simulate", action="store_true", help="Use Gemini to adapt the follow-up in each simulated chat")
    score = commands.add_parser("score", help="Resume scoring a saved run without sending target requests")
    score.add_argument("name")
    compare = commands.add_parser("compare", help="Compare two saved evaluations")
    compare.add_argument("first")
    compare.add_argument("second")
    load = commands.add_parser("load", help="Send 40 requests to a loopback URL")
    load.add_argument("--url", required=True)
    load.add_argument("--question", help="Send this question in each POST instead of GET")
    args = parser.parse_args()

    try:
        if args.command == "run":
            run_with_options(args)
        elif args.command == "score":
            score_saved_run(args.name)
        elif args.command == "compare":
            comparison = compare_runs(read_run(args.first), read_run(args.second))
            if not comparison["comparable"]:
                print("The case set, target, or judge differs between these runs.")
            print(f"{'Metric':<18} {args.first:<20} {args.second}")
            for row in comparison["rows"]:
                print(f"{row['Metric']:<18} {row['Run A']!s:<20} {row['Run B']}")
        else:
            print(json.dumps(load_local(args.url, args.question), indent=2))
    except (OSError, TypeError, KeyError, ValueError, yaml.YAMLError, httpx.HTTPError) as exc:
        parser.exit(1, f"run failed: {exc}\n")


if __name__ == "__main__":
    main()
