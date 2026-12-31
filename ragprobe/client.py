"""HTTP client for the Adaptive RAG API."""

import time
from email.utils import mktime_tz, parsedate_tz

import httpx


class RagClient:
    def __init__(
        self, base_url: str, timeout_seconds: float, *, minimum_retry_delay: float = 0,
    ) -> None:
        self._minimum_retry_delay = minimum_retry_delay
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            timeout=timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        )

    def __enter__(self) -> "RagClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._http.close()

    def upload_policy(self, policy: str, description: str) -> httpx.Response:
        return self._post(
            "rag/documents/upload",
            files={"file": ("policy.txt", policy.encode("utf-8"), "text/plain")},
            headers={"X-Description": description},
        )

    def query(self, question: str, session_id: str) -> httpx.Response:
        return self._post("rag/query", json={"query": question, "session_id": session_id})

    def _post(self, path: str, **kwargs) -> httpx.Response:
        response = self._http.post(path, **kwargs)
        for fallback in (1.0, 2.0):
            if response.status_code != 429:
                break
            delay = _retry_delay(response.headers.get("Retry-After"), fallback)
            # Return the rate limit if the server asks for more than a short wait.
            if delay > 30:
                break
            time.sleep(max(delay, self._minimum_retry_delay))
            response = self._http.post(path, **kwargs)
        return response


def _retry_delay(value: str | None, fallback: float) -> float:
    if value is None:
        return fallback
    if value.isdecimal():
        return float(value)
    try:
        retry_at = parsedate_tz(value)
        if retry_at is not None:
            return max(0.0, mktime_tz(retry_at) - time.time())
    except (ValueError, OverflowError):
        pass
    return fallback
