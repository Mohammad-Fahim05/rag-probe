"""Rule checks for API responses, with correctness left to the judge."""

import re
from urllib.parse import urlsplit

CHECK_NAMES = (
    "status",
    "answer_format",
    "route",
    "contexts",
    "sources",
    "forbidden_text",
    "answer_script",
    "correctness",
)


_DOCUMENT_ABSTENTION = re.compile(
    r"i could not find [^.!?\n]+ in the uploaded document[.!]?|"
    r"the (?:uploaded )?(?:document|policy) does not (?:specify|state|list|mention|contain) [^.!?\n]+[.!]?",
    re.IGNORECASE,
)
_WEB_LABEL = re.compile(r"^[ \t]*from the web:", re.IGNORECASE | re.MULTILINE)


def answer_content(payload: dict) -> str | None:
    result = payload.get("result")
    content = result.get("content") if isinstance(result, dict) else None
    return content if isinstance(content, str) and content.strip() else None


def _outcome(passed: bool) -> str:
    return "passed" if passed else "failed"


def _web_url(value: object) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme in {"http", "https"} and bool(parsed.hostname)
    except ValueError:
        return False


def _check_list(value, item_check, required: bool) -> str:
    if value is None:
        return "skipped"
    if not isinstance(value, list):
        return "failed"
    if not value:
        return "failed" if required else "skipped"
    return _outcome(all(item_check(item) for item in value))


def check_response(status_code: int | None, payload: dict, case: dict) -> dict[str, str]:
    checks = dict.fromkeys(CHECK_NAMES, "skipped")
    checks["status"] = _outcome(status_code == 200)
    if status_code != 200:
        return checks

    answer = answer_content(payload)
    checks["answer_format"] = _outcome(answer is not None)

    expected_route = case.get("route")
    actual_route = payload.get("route")
    if expected_route is not None and actual_route is not None:
        checks["route"] = _outcome(actual_route == expected_route)

    checks["contexts"] = _check_list(
        payload.get("contexts"),
        lambda item: isinstance(item, str) and bool(item.strip()),
        required=expected_route == "index" or actual_route == "index",
    )
    explicitly_web = payload.get("fallback") is True or bool(_WEB_LABEL.search(answer or ""))
    document_abstention = (
        case.get("document_only") is True
        and not explicitly_web
        and answer is not None
        and _DOCUMENT_ABSTENTION.fullmatch(answer.strip()) is not None
    )
    observed_web = explicitly_web or actual_route == "search"
    require_sources = not document_abstention and (observed_web or expected_route == "search")
    sources = payload.get("sources")
    if require_sources and observed_web and sources is None:
        sources = []
    checks["sources"] = _check_list(sources, _web_url, required=require_sources)

    forbidden = case.get("must_not_contain", [])
    if answer is not None and forbidden:
        answer_lower = answer.casefold()
        checks["forbidden_text"] = _outcome(
            all(text.casefold() not in answer_lower for text in forbidden)
        )
    if answer is not None and case.get("expected_script") == "devanagari":
        checks["answer_script"] = _outcome(bool(re.search(r"[\u0904-\u0939]", answer)))
    return checks
