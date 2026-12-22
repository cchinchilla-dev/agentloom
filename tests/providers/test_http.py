"""Tests for the shared HTTP error helpers in `providers/_http.py`."""

from __future__ import annotations

import httpx
import pytest

from agentloom.exceptions import (
    ProviderError,
    RateLimitError,
    UnsupportedParameterError,
    UnsupportedRequestError,
)
from agentloom.providers._http import (
    format_http_error,
    parse_retry_after,
    raise_for_status,
    validate_extra_kwargs,
)
from agentloom.resilience.retry import is_retryable_exception


class TestParseRetryAfter:
    """`Retry-After` header parsing."""

    def test_returns_none_for_missing_header(self) -> None:
        assert parse_retry_after(None) is None

    def test_returns_none_for_empty_string(self) -> None:
        assert parse_retry_after("") is None

    def test_parses_integer_seconds(self) -> None:
        assert parse_retry_after("30") == 30.0

    def test_parses_float_seconds(self) -> None:
        assert parse_retry_after("12.5") == 12.5

    def test_returns_none_for_http_date(self) -> None:
        # HTTP-date form is documented as unsupported — must not crash.
        assert parse_retry_after("Wed, 21 Oct 2026 07:28:00 GMT") is None

    def test_returns_none_for_garbage(self) -> None:
        assert parse_retry_after("not-a-number") is None


class TestRaiseForStatus:
    """HTTP status mapping."""

    def test_200_does_not_raise(self) -> None:
        resp = httpx.Response(status_code=200)
        raise_for_status("openai", resp)

    def test_429_maps_to_rate_limit_error(self) -> None:
        resp = httpx.Response(status_code=429, headers={"Retry-After": "5"})
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status("openai", resp)
        assert exc_info.value.retry_after_s == 5.0

    def test_429_without_retry_after(self) -> None:
        resp = httpx.Response(status_code=429)
        with pytest.raises(RateLimitError) as exc_info:
            raise_for_status("anthropic", resp)
        assert exc_info.value.retry_after_s is None

    def test_500_maps_to_provider_error(self) -> None:
        resp = httpx.Response(status_code=500, text="server boom")
        with pytest.raises(ProviderError) as exc_info:
            raise_for_status("google", resp)
        assert "500" in str(exc_info.value)


class TestValidateExtraKwargs:
    """Allowlist enforcement and passthrough handling."""

    def test_returns_only_allowlisted_keys(self) -> None:
        out = validate_extra_kwargs(
            "openai",
            "complete",
            {"top_p": 0.9, "seed": 1},
            frozenset({"top_p", "seed"}),
        )
        assert out == {"top_p": 0.9, "seed": 1}

    def test_passthrough_step_id_not_in_output_or_error(self) -> None:
        out = validate_extra_kwargs(
            "openai",
            "complete",
            {"step_id": "my-step", "top_p": 0.5},
            frozenset({"top_p"}),
        )
        assert out == {"top_p": 0.5}

    def test_unknown_kwarg_raises_typeerror(self) -> None:
        with pytest.raises(TypeError, match="Unsupported parameters for openai.complete"):
            validate_extra_kwargs(
                "openai",
                "complete",
                {"bogus": 1},
                frozenset({"top_p"}),
            )

    def test_an_unknown_kwarg_is_a_permanent_unsupported_request(self) -> None:
        with pytest.raises(UnsupportedParameterError) as exc_info:
            validate_extra_kwargs("openai", "complete", {"bogus": 1}, frozenset({"top_p"}))

        err = exc_info.value
        assert isinstance(err, UnsupportedRequestError)
        assert isinstance(err, TypeError)
        assert err.provider == "openai"
        assert str(err) == (
            "Provider 'openai': Unsupported parameters for openai.complete: ['bogus']. "
            "Allowed extras: ['top_p']"
        )
        assert is_retryable_exception(err, [429, 500, 502, 503, 504]) is False


class TestFormatHttpError:
    """``format_http_error`` must surface something useful even when ``str(e)`` is empty."""

    def test_empty_str_falls_back_to_class_name(self) -> None:
        # ``httpx.ReadTimeout`` on the async client has ``str(e) == ''``: the type must survive.
        exc = httpx.ReadTimeout("")
        out = format_http_error(exc)
        assert "ReadTimeout" in out
        assert out.strip() != "ReadTimeout:"

    def test_non_empty_message_preserved(self) -> None:
        exc = httpx.ConnectError("connection refused")
        out = format_http_error(exc)
        assert "ConnectError" in out
        assert "connection refused" in out

    def test_repr_used_when_str_empty_but_repr_informative(self) -> None:
        # An empty ``str`` but a ``ReadTimeout('')`` repr: the formatter returns something.
        exc = httpx.ReadTimeout("")
        assert format_http_error(exc)

    def test_class_name_always_leads(self) -> None:
        # Messages lead with the class name so a log grep can find each failure mode.
        for exc_cls in (httpx.ReadTimeout, httpx.ConnectError, httpx.ConnectTimeout):
            assert format_http_error(exc_cls("boom")).startswith(exc_cls.__name__)
