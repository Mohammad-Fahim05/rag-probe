"""Summarize a baseline and write its raw results and Markdown report."""

import json
import math
import os
import re
from collections import Counter, defaultdict
from contextlib import contextmanager
from html import escape
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

from ragprobe.checks import CHECK_NAMES


def _ragas_summary(results: list[dict], name: str) -> dict:
    outcomes = [row.get("ragas", {}).get(name, {"status": "skipped"}) for row in results]
    values = [row["score"] for row in outcomes if row["status"] == "scored"]
    return {
        "mean": mean(values) if values else None,
        "scored": len(values),
        "skipped": sum(row["status"] == "skipped" for row in outcomes),
        "errors": sum(row["status"] == "error" for row in outcomes),
    }


def summarize(results: list[dict]) -> dict:
    checks = {
        name: {"passed": 0, "failed": 0, "skipped": 0} for name in CHECK_NAMES
    }
    for result in results:
        for name in CHECK_NAMES:
            checks[name][result["checks"].get(name, "skipped")] += 1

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
        "judge_errors": sum(
            result.get("judge", {}).get("status") == "error" for result in results
        ),
        "ragas": {
            name: _ragas_summary(results, name)
            for name in ("faithfulness", "context_recall")
        },
    }


def format_seconds(seconds: float | None) -> str:
    return f"{seconds:.2f} s" if seconds is not None else "skipped"


def failure_rows(results: list[dict]) -> list[dict]:
    by_check = defaultdict(Counter)
    for result in results:
        persona = result.get("persona") or "Fixed case"
        for name, status in result["checks"].items():
            if status == "failed":
                by_check[name][persona] += 1
        if result.get("simulation_error"):
            by_check["simulator_fallback"][persona] += 1
        if result.get("error") and not any(status == "failed" for status in result["checks"].values()):
            by_check["request_error"][persona] += 1

    ranked = sorted(by_check.items(), key=lambda item: (-item[1].total(), item[0]))
    return [
        {"check": name, "chats": counts.total(), "by_persona": dict(sorted(counts.items()))}
        for name, counts in ranked
    ]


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
        "Answer format checks only that `result.content` is non-empty text. "
        "Contexts and sources checks validate returned fields. Missing optional fields are skipped.",
        "",
        "## Rule results",
        "",
        "| Check | Passed | Failed | Skipped |",
        "| --- | ---: | ---: | ---: |",
    ]
    if recovery := run.get("recovery"):
        rerun = ", ".join(recovery["target_cases"]) or "none"
        rescored = ", ".join(recovery["scoring_cases"]) or "none"
        lines[2:2] = [
            "",
            f"Recovery of previously recorded run `{recovery['original_run']}`.",
            f"Target cases rerun — {rerun}. Cases sent back to scoring — {rescored}.",
        ]

    for name, counts in summary["checks"].items():
        lines.append(f"| {name} | {counts['passed']} | {counts['failed']} | {counts['skipped']} |")

    if run.get("judge_model"):
        model = run["judge_model"]
        correctness = summary["checks"]["correctness"]
        scored = correctness["passed"] + correctness["failed"]
        lines += [
            "",
            "## Model scoring",
            "",
            f"Gemini judge `{model}` rated {correctness['passed']} of {scored} judged answers correct.",
            f"Correctness skipped — {correctness['skipped']}. Judge errors — {summary['judge_errors']}.",
            "",
            "| Ragas metric | Mean | Scored | Skipped | Errors |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, metric in summary["ragas"].items():
            value = f"{metric['mean']:.3f}" if metric["mean"] is not None else "skipped"
            lines.append(
                f"| {name} | {value} | {metric['scored']} | {metric['skipped']} | {metric['errors']} |"
            )
    else:
        lines += ["", "Answer correctness was skipped because LLM scoring was disabled."]

    if any(row.get("persona") for row in run["results"]):
        mode = run.get("simulator_model") or "scripted"
        lines += ["", "## Ranked failures", "", f"Follow-up mode — {mode}.", ""]
        failures = failure_rows(run["results"])
        if failures:
            lines += [
                "| Check | Affected chats | Share of chats | Personas |",
                "| --- | ---: | ---: | --- |",
            ]
            for row in failures:
                breakdown = ", ".join(f"{name} ({count})" for name, count in row["by_persona"].items())
                share = row["chats"] / summary["cases"]
                lines.append(f"| {row['check']} | {row['chats']} | {share:.0%} | {breakdown} |")
        else:
            lines.append("No failures were recorded by the checks that ran.")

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

    if run.get("scoring_pause"):
        lines += ["", run["scoring_pause"]]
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


@contextmanager
def lock_scoring(directory: Path):
    with (directory / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Run already in use: {directory.name}") from error
        yield


def write_results(directory: Path, run: dict) -> None:
    with NamedTemporaryFile("w", dir=directory, encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
        try:
            json.dump(run, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            file.close()
            pending.replace(directory / "results.json")
        finally:
            file.close()
            pending.unlink(missing_ok=True)


def write_run(directory: Path, run: dict) -> dict:
    write_results(directory, run)
    summary = summarize(run["results"])
    (directory / "report.md").write_text(render_report(run, summary), encoding="utf-8")
    return summary


def valid_run_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name)) and not name.endswith(".")


def runs_directory() -> Path:
    checkout = Path(__file__).resolve().parents[1]
    configured = os.getenv("RAGPROBE_OUTPUT_DIR")
    directory = Path(configured).expanduser() if configured else checkout.parent / "rag-probe-data"
    directory = directory.resolve()
    if directory.is_relative_to(checkout):
        raise ValueError("Choose an output folder outside the rag-probe checkout")
    return directory


def read_run(name: str) -> dict:
    if not valid_run_name(name):
        raise ValueError("Invalid run name")
    return json.loads((runs_directory() / name / "results.json").read_text(encoding="utf-8"))


def compare_runs(first: dict, second: dict) -> dict:
    summaries = [summarize(run["results"]) for run in (first, second)]

    def correctness(summary):
        check = summary["checks"]["correctness"]
        total = check["passed"] + check["failed"]
        return f"{check['passed']}/{total} judged" if total else "skipped"

    def metric(summary, name):
        result = summary["ragas"][name]
        if not result["scored"]:
            return "skipped"
        return f"{result['mean']:.3f} ({result['scored']} scored)"

    def cases(run):
        return sorted(
            (row["case_id"], row["repeat"], row.get("question") or "", row.get("reference") or "")
            for row in run["results"]
        )

    rows = [
        ("Cases", *(summary["cases"] for summary in summaries)),
        ("HTTP 200", *(summary["http_200"] for summary in summaries)),
        ("Request errors", *(summary["errors"] for summary in summaries)),
        ("Median", *(format_seconds(summary["median_seconds"]) for summary in summaries)),
        ("P95", *(format_seconds(summary["p95_seconds"]) for summary in summaries)),
        ("Correctness", *(correctness(summary) for summary in summaries)),
        ("Faithfulness", *(metric(summary, "faithfulness") for summary in summaries)),
        ("Context recall", *(metric(summary, "context_recall") for summary in summaries)),
    ]
    comparable = (
        cases(first) == cases(second)
        and first.get("base_url") == second.get("base_url")
        and first.get("judge_model") == second.get("judge_model")
        and first.get("simulator_model") == second.get("simulator_model")
    )
    return {
        "comparable": comparable,
        "rows": [{"Metric": name, "Run A": a, "Run B": b} for name, a, b in rows],
    }


def run_dashboard() -> None:
    import os

    import httpx
    import streamlit as st

    st.set_page_config(page_title="rag-probe", page_icon=":material/analytics:", layout="wide")
    st.html(Path(__file__).resolve().with_name("workspace.css"))
    api_base = os.getenv("RAGPROBE_API_URL", "http://127.0.0.1:8001").rstrip("/")
    target_ui = os.getenv("RAGPROBE_TARGET_UI", "http://127.0.0.1:8501")

    def call(method, path, timeout=8, **kwargs):
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client:
                response = client.request(method, f"{api_base}{path}", **kwargs)
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            st.error(f"Could not reach the evaluator API at {api_base}.")
            return None
        if not response.is_success:
            detail = payload.get("detail") if isinstance(payload, dict) else None
            st.error(detail if isinstance(detail, str) else f"Request rejected (HTTP {response.status_code}).")
            return None
        return payload

    target = call("GET", "/target")
    st.html(f"""
        <div class="masthead">
            <div class="brand"><span class="brand-mark" aria-hidden="true">RP</span> rag-probe</div>
            <nav class="masthead-links" aria-label="Project tools">
                <a href="{escape(target_ui, quote=True)}" target="_blank" rel="noopener">Adaptive RAG</a>
                <a href="{escape(api_base, quote=True)}/docs" target="_blank" rel="noopener">Evaluator API</a>
            </nav>
        </div>
        <header class="page-intro">
            <h1>RAG evaluation</h1>
            <p>Send a request to Adaptive RAG or run a suite to see where answers fail.</p>
        </header>
    """)
    if target is None:
        st.stop()
    target_state = "Connected" if target["online"] else "Unreachable"
    st.html(
        f'<div class="target-state" data-online="{str(target["online"]).lower()}">'
        f'<b>{target_state}</b><span>{escape(target["base_url"])}</span></div>'
    )
    saved = call("GET", "/runs") or []

    def live_probe():
        st.header("Live probe")
        st.caption("Send one question in a fresh session.")
        with st.form("live-probe"):
            question = st.text_area(
                "Question for Adaptive RAG",
                placeholder="What is the daily meal reimbursement cap in the travel policy?",
                max_chars=2000,
                height=112,
            )
            submitted = st.form_submit_button(
                "Send to Project 1", type="primary", icon=":material/send:"
            )
        if submitted:
            if question.strip():
                with st.spinner("Waiting for Adaptive RAG..."):
                    st.session_state["probe_reply"] = call(
                        "POST", "/probe", timeout=170, json={"question": question.strip()}
                    )
            else:
                st.warning("Enter a question.")
        if reply := st.session_state.get("probe_reply"):
            st.caption(
                f"HTTP {reply['status_code'] or 'unavailable'}  |  "
                f"{format_seconds(reply['latency_seconds'])}  |  "
                f"Route {reply['route'] or 'unavailable'}"
            )
            if reply["error"]:
                st.error(reply["error"])
            elif reply["answer"]:
                st.subheader("Project 1 answer")
                st.text(reply["answer"])
            with st.expander("Request sent to Project 1"):
                st.code(f"POST {reply['request_url']}", language=None)
                st.text(f"Session ID  {reply['session_id']}")
                st.text(reply["question"])
            with st.expander("Rule checks"):
                st.table([{"Check": name, "Result": outcome} for name, outcome in reply["checks"].items()])

    def latest_run():
        st.header("Latest evaluation")
        if not saved:
            st.caption("Run an evaluation to see request results here.")
            return
        detail = call("GET", f"/runs/{saved[0]}")
        if not detail:
            return
        run = detail["run"]
        summary = summarize(run["results"])
        st.subheader(run["name"])
        checks = failure_rows(run["results"])
        st.table([
            {"Measure": "HTTP 200", "Result": f"{summary['http_200']} / {summary['cases']}"},
            {"Measure": "Median latency", "Result": format_seconds(summary["median_seconds"])},
            {"Measure": "Most common failure", "Result": (
                checks[0]["check"].replace("_", " ") if checks else "None recorded"
            )},
        ])
        st.button(
            "View evaluation", icon=":material/description:", on_click=open_evaluation
        )

    def open_evaluation():
        st.session_state["evaluation_view"] = "Runs"
        st.session_state["saved_evaluation"] = saved[0]

    def evaluations():
        st.header("Evaluation runs")
        with st.form("evaluation-run"):
            name = st.text_input("Run name")
            suites = {
                "simulation-quick": "Persona smoke test · 4 chats",
                "simulation": "Full persona suite · 40 chats",
                "dev": "Development cases",
                "holdout": "Holdout cases",
                "all": "All fixed cases",
            }
            split = st.selectbox("Suite", list(suites), format_func=suites.get)
            upload = st.checkbox("Upload fictional test policy")
            st.caption("Uploading replaces the active document in Adaptive RAG.")
            scoring = st.checkbox("Score with Gemini and Ragas")
            simulate = st.checkbox("Adapt persona follow-ups with Gemini")
            start = st.form_submit_button("Start evaluation", type="primary", icon=":material/play_arrow:")
        if start:
            job = call(
                "POST", "/runs",
                json={
                    "name": name.strip(), "split": split, "upload": upload,
                    "no_llm": not scoring, "simulate": simulate,
                },
            )
            if job:
                st.session_state["active_run"] = job["name"]

        @st.fragment(run_every=3)
        def watch_run():
            if active := st.session_state.get("active_run"):
                job = call("GET", f"/jobs/{active}")
                if job and job["status"] == "running":
                    st.info(f"Evaluation {active} is running.")
                elif job and job["status"] == "failed":
                    st.error(job["error"])
                elif job:
                    st.session_state.pop("active_run", None)
                    st.rerun()

        watch_run()
        if saved:
            st.subheader("Saved evaluations")
            selected = st.selectbox("Saved evaluation", saved, key="saved_evaluation")
            detail = call("GET", f"/runs/{selected}")
            if detail:
                records = detail["run"]["results"]
                st.caption("The results reflect the target version used for this run.")
                with st.expander("Evaluation report", expanded=True):
                    st.markdown(detail["report"])
                if records:
                    record_index = st.selectbox(
                        "Request transcript", range(len(records)),
                        format_func=lambda index: (
                            f"{records[index]['case_id']} · repeat {records[index]['repeat']}"
                        ),
                    )
                    record = records[record_index]
                    with st.expander("View conversation", expanded=False):
                        st.code(f"POST {detail['run']['base_url'].rstrip('/')}/rag/query", language=None)
                        st.text(f"Session ID  {record['session_id']}")
                        turns = [*record["setup"], record]
                        for turn in turns:
                            st.text(f"User  {turn['question']}")
                            outcome = turn["answer"] or turn["error"] or "Question skipped"
                            st.text(f"Project 1  {outcome}")
                            st.caption(f"HTTP {turn['status_code']} · {format_seconds(turn['latency_seconds'])}")
                st.download_button(
                    "Download results JSON",
                    json.dumps(detail["run"], indent=2, ensure_ascii=False),
                    file_name=f"{selected}.json",
                    mime="application/json",
                    icon=":material/download:",
                )
        else:
            st.info("Saved evaluations will appear here.")

    def compare_view():
        st.header("Compare evaluations")
        if len(saved) < 2:
            st.info("Save two evaluations to compare them.")
        else:
            with st.form("compare"):
                first = st.selectbox("Run A", saved, index=1)
                second = st.selectbox("Run B", saved, index=0)
                submitted = st.form_submit_button("Compare runs", type="primary", icon=":material/compare_arrows:")
            if submitted:
                st.session_state["comparison"] = call(
                    "GET", "/compare", params={"first": first, "second": second}
                )
            if comparison := st.session_state.get("comparison"):
                st.caption(f"Comparing {comparison['first']} with {comparison['second']}")
                if not comparison["comparable"]:
                    st.warning("The case set, target, or judge differs between these runs.")
                st.table(comparison["rows"])

    def load_view():
        st.header("Local load")
        st.caption("Send 40 health checks and count HTTP responses.")
        with st.form("local-load"):
            health = st.selectbox("Health endpoint", ["Evaluator", "Project 1"])
            submitted = st.form_submit_button("Run health checks", type="primary", icon=":material/speed:")
        if submitted:
            with st.spinner("Sending requests..."):
                st.session_state["load_result"] = call(
                    "POST", "/load", timeout=220, params={"target": health}
                )
        if result := st.session_state.get("load_result"):
            st.caption(result["url"])
            st.table([{"Outcome": status, "Count": count} for status, count in result["counts"].items()])
            st.write(result["rate_limit"])

    views = ("Live probe", "Runs", "Compare", "Local load")
    with st.container(key="view_navigation"):
        view = st.segmented_control(
            "Evaluation view", views, default=views[0], key="evaluation_view",
            label_visibility="collapsed",
        )
    if view == "Runs":
        evaluations()
    elif view == "Compare":
        compare_view()
    elif view == "Local load":
        load_view()
    else:
        main, aside = st.columns((2, 1))
        with main:
            live_probe()
        with aside.container(key="latest_run"):
            latest_run()


if __name__ == "__main__":
    run_dashboard()
