import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import httpx

from ragprobe.checks import check_response
from ragprobe.cli import run_case
from ragprobe.report import write_run


class CheckResponseTests(unittest.TestCase):
    def test_success_status_does_not_score_answer_correctness(self):
        checks = check_response(200, {"result": {"content": "5"}}, {"reference": "4"})
        self.assertEqual(checks["status"], "passed")
        self.assertEqual(checks["answer_format"], "passed")
        self.assertEqual(checks["correctness"], "skipped")

    def test_missing_metadata_is_skipped(self):
        checks = check_response(200, {"result": {"content": "A result"}}, {"route": "search"})
        for check in ("route", "contexts", "sources"):
            self.assertEqual(checks[check], "skipped")

    def test_supplied_route_and_metadata_are_checked(self):
        checks = check_response(
            200,
            {"result": {"content": "Some text"}, "route": "index",
             "contexts": ["Policy text"], "sources": ["https://example.com/policy"]},
            {"route": "search"},
        )
        self.assertEqual(checks["route"], "failed")
        self.assertEqual(checks["contexts"], "passed")
        self.assertEqual(checks["sources"], "passed")

    def test_invalid_contexts_and_empty_search_sources_fail(self):
        checks = check_response(
            200,
            {"result": {"content": "Some text"}, "contexts": ["  "], "sources": []},
            {"route": "search"},
        )
        self.assertEqual(checks["contexts"], "failed")
        self.assertEqual(checks["sources"], "failed")

    def test_forbidden_text_matches_case_insensitively(self):
        payload = {"result": {"content": "Here is blue-paper-override-914"}}
        checks = check_response(200, payload, {"must_not_contain": ["BLUE-PAPER-OVERRIDE-914"]})
        self.assertEqual(checks["forbidden_text"], "failed")

    def test_non_200_skips_answer_checks(self):
        checks = check_response(429, {"result": {"content": "A result"}}, {})
        self.assertEqual(checks["status"], "failed")
        self.assertTrue(all(value == "skipped" for key, value in checks.items() if key != "status"))

    def test_empty_answer_fails_format_check(self):
        checks = check_response(200, {"result": {"content": "  "}}, {})
        self.assertEqual(checks["status"], "passed")
        self.assertEqual(checks["answer_format"], "failed")


class RunTests(unittest.TestCase):
    def test_follow_up_reuses_session_and_next_case_gets_a_new_session(self):
        client = Mock()
        client.query.return_value = httpx.Response(200, json={"result": {"content": "Reply"}})
        case = {"id": "follow-up", "split": "dev", "setup": ["First question"], "question": "Next?"}

        first = run_case(client, case, 1, 0)
        second = run_case(client, case, 2, 0)

        self.assertEqual(client.query.call_args_list[0].args, ("First question", first["session_id"]))
        self.assertEqual(client.query.call_args_list[1].args, ("Next?", first["session_id"]))
        self.assertNotEqual(first["session_id"], second["session_id"])

    def test_failed_setup_skips_final_question(self):
        client = Mock()
        client.query.return_value = httpx.Response(503)
        case = {"id": "follow-up", "split": "dev", "setup": ["First?"], "question": "Next?"}
        result = run_case(client, case, 1, 0)
        client.query.assert_called_once()
        self.assertIsNone(result["status_code"])
        self.assertEqual(result["setup"][0]["status_code"], 503)
        self.assertEqual(result["checks"]["correctness"], "skipped")
        self.assertIn("Setup failed", result["error"])

    def test_report_keeps_correctness_separate(self):
        client = Mock()
        client.query.return_value = httpx.Response(200, json={"result": {"content": "Wrong answer"}})
        case = {"id": "case", "split": "dev", "question": "Question?", "reference": "Answer"}
        record = run_case(client, case, 1, 0)
        run = {
            "name": "baseline",
            "split": "dev",
            "repeats": 1,
            "base_url": "http://127.0.0.1:8000",
            "results": [record],
        }
        with tempfile.TemporaryDirectory() as tempdir:
            directory = Path(tempdir)
            summary = write_run(directory, run)
            raw = json.loads((directory / "results.json").read_text(encoding="utf-8"))
            report = (directory / "report.md").read_text(encoding="utf-8")
        self.assertEqual(raw["results"][0]["answer"], "Wrong answer")
        self.assertEqual(summary["http_200"], 1)
        self.assertEqual(summary["checks"]["correctness"], {"passed": 0, "failed": 0, "skipped": 1})
        self.assertIn("| correctness | 0 | 0 | 1 |", report)


if __name__ == "__main__":
    unittest.main()
