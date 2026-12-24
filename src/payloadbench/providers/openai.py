"""Any endpoint that speaks the OpenAI ``/chat/completions`` protocol."""

from __future__ import annotations

import email.utils
import logging
import random
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from payloadbench.errors import ProviderError
from payloadbench.models import Reply

DEFAULT_BASE_URL = "https://api.openai.com/v1"
MAX_RETRIES = 4
MAX_WAIT = 120.0
_log = logging.getLogger(__name__)  # unconfigured, warnings go to stderr
_RESERVED = {"model", "messages", "stream", "n"}


class OpenAICompatibleProvider:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        params: Mapping[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        params = dict(params or {})
        if clash := _RESERVED & params.keys():
            raise ProviderError(f"parameter {min(clash)!r} cannot be overridden")
        self._key = (api_key or "").strip()
        if not (self._key.isascii() and self._key.isprintable()):
            raise ProviderError("the API key contains characters that cannot be sent")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._body = {"model": model, **params}
        self._sleep = sleep
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
            timeout=httpx.Timeout(120, connect=10),
            transport=transport,
        )
        self.identity: Mapping[str, Any] = {"url": self._url, **self._body}

    def complete(self, prompt: str) -> Reply:
        body = {**self._body, "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(MAX_RETRIES + 1):
            wait = 2.0**attempt * random.uniform(0.5, 1)
            started = time.perf_counter()
            try:
                response = self._client.post(self._url, json=body)
            except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
                raise ProviderError(f"invalid base URL {self._url!r}: {exc}") from exc
            except httpx.TransportError as exc:
                problem = f"{type(exc).__name__}: {exc}"
            else:
                if response.is_success:
                    return _reply(response, time.perf_counter() - started)
                problem = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code != 429 and response.status_code < 500:
                    break
                wait = _retry_after(response) or wait
                if wait > MAX_WAIT:
                    problem += f" (asked to retry after {wait:.0f} s)"
                    break
            if attempt < MAX_RETRIES:
                reason = " ".join(self._redact(problem).split())
                _log.warning("%s. Retry %d of %d in %.0f s", reason, attempt + 1, MAX_RETRIES, wait)
                self._sleep(wait)
        raise ProviderError(self._redact(f"the model request failed. {problem}"))

    def _redact(self, message: str) -> str:
        """Some servers echo the key they were given."""
        return message.replace(self._key, "[API key]") if self._key else message


def _reply(response: httpx.Response, seconds: float) -> Reply:
    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, LookupError, TypeError) as exc:
        raise ProviderError("the server's reply is not a chat completion") from exc
    return Reply(
        text=content if isinstance(content, str) else "",  # refusals have no content
        seconds=seconds,
        input_tokens=_count(data, "usage", "prompt_tokens"),
        cached_tokens=_count(data, "usage", "prompt_tokens_details", "cached_tokens"),
        output_tokens=_count(data, "usage", "completion_tokens"),
    )


def _count(data: Any, *path: str) -> int | None:
    """A token count, or ``None``: servers may leave out any part of ``usage``."""
    for key in path:
        data = data.get(key) if isinstance(data, dict) else None
    return data if isinstance(data, int) else None


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds to wait, from either form of the header: a number or an HTTP date."""
    value = response.headers.get("Retry-After", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None
