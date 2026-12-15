"""Shared HTTP error helpers for provider adapters.

Centralizes the 429/5xx mapping and extra-kwarg allowlisting so every
adapter handles ``Retry-After`` uniformly and never silently drops a
caller-supplied payload key.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx

from agentloom.exceptions import ProviderError, RateLimitError, UnsupportedParameterError

# Bookkeeping kwargs a caller may pass to any adapter: ignored, neither rejected nor sent.
_PASSTHROUGH_KWARGS = frozenset({"step_id"})


def format_http_error(exc: BaseException) -> str:
    """Format an ``httpx.HTTPError`` for a ``ProviderError`` message.

    ``httpx.ReadTimeout`` / ``ConnectTimeout`` / ``ConnectError`` on the
    async client return an empty ``str(e)``, which surfaces as
    ``"HTTP error: "`` — useless for debugging. Fall back to the class
    name (with any repr detail) when the message is empty.
    """
    msg = str(exc).strip()
    if not msg:
        rep = repr(exc)
        # A bare ``Cls()`` repr adds nothing to the class name, so use the name alone.
        msg = rep if rep and rep != type(exc).__name__ + "()" else type(exc).__name__
    return f"{type(exc).__name__}: {msg}"


def parse_retry_after(value: str | None) -> float | None:
    """Parse the ``Retry-After`` header as seconds.

    The HTTP-date form is not supported: the providers supported here send
    integer seconds.
    """
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def raise_for_status(provider: str, response: httpx.Response) -> None:
    """Map an HTTP response to the right exception type.

    429 → ``RateLimitError`` so the gateway can back off the rate-limiter
    bucket without counting the call against the circuit breaker.
    Any other status but 200 → ``ProviderError``.
    """
    if response.status_code == 429:
        raise RateLimitError(
            provider,
            retry_after_s=parse_retry_after(response.headers.get("Retry-After")),
        )
    if response.status_code != 200:
        raise ProviderError(
            provider,
            f"API error {response.status_code}: {response.text}",
            status_code=response.status_code,
        )


def json_body(provider: str, response: httpx.Response) -> Any:
    """The parsed body of a successful response; a body that isn't JSON is a ``ProviderError``."""
    try:
        return response.json()
    except ValueError as e:  # also what a body that isn't valid UTF-8 raises
        raise ProviderError(provider, f"response is not valid JSON: {response.text[:200]}") from e


async def wrap_stream_errors(provider: str, chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Yield *chunks*, a network failure as the ``ProviderError`` a non-streamed call gets."""
    try:
        async for chunk in chunks:
            yield chunk
    except httpx.HTTPError as e:
        raise ProviderError(provider, format_http_error(e)) from e


def validate_extra_kwargs(
    provider: str,
    method: str,
    kwargs: dict[str, Any],
    allowlist: frozenset[str],
) -> dict[str, Any]:
    """Return only the allowlisted keys; raise ``UnsupportedParameterError`` on anything unknown."""
    unknown = set(kwargs) - allowlist - _PASSTHROUGH_KWARGS
    if unknown:
        raise UnsupportedParameterError(
            provider,
            f"Unsupported parameters for {provider}.{method}: {sorted(unknown)}. "
            f"Allowed extras: {sorted(allowlist)}",
        )
    return {k: v for k, v in kwargs.items() if k in allowlist}
