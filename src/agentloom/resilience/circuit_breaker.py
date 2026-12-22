"""Circuit breaker pattern for provider failure isolation."""

from __future__ import annotations

import time
from collections.abc import Callable, Coroutine
from enum import StrEnum
from typing import Any, TypeVar

import anyio

from agentloom.exceptions import CircuitOpenError

T = TypeVar("T")


class CircuitState(StrEnum):
    """Circuit breaker states."""

    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Failures exceeded threshold, rejecting calls
    HALF_OPEN = "half_open"  # Testing if provider has recovered


class CircuitBreaker:
    """Circuit breaker for isolating failing providers.

    States:
        CLOSED  -> OPEN: after `fail_threshold` consecutive failures
        OPEN    -> HALF_OPEN: after `reset_timeout` seconds
        HALF_OPEN -> CLOSED: on success
        HALF_OPEN -> OPEN: on failure
    """

    # Callback type: (name, old_state, new_state) -> None
    OnStateChange = Callable[[str, "CircuitState", "CircuitState"], None]

    def __init__(
        self,
        name: str = "",
        fail_threshold: int = 5,
        reset_timeout: float = 60.0,
        half_open_max_calls: int = 1,
        on_state_change: OnStateChange | None = None,
    ) -> None:
        self.name = name
        self.fail_threshold = fail_threshold
        self.reset_timeout = reset_timeout
        self.half_open_max_calls = half_open_max_calls
        self.on_state_change = on_state_change

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._half_open_calls = 0
        self._half_open_period = 0

    @property
    def state(self) -> CircuitState:
        """Current circuit state — pure read, no side effects."""
        return self._state

    def _maybe_transition_to_half_open(self) -> CircuitState:
        """Transition OPEN -> HALF_OPEN if the reset timeout has elapsed.

        Returns the state after any transition. The admission helpers
        (``call``/``allow_request``) and the gateway call it before deciding
        whether a new request may proceed; reading ``self.state`` is
        side-effect-free.
        """
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._last_failure_time >= self.reset_timeout:
                self._set_state(CircuitState.HALF_OPEN)
                self._half_open_calls = 0
                self._half_open_period += 1
        return self._state

    def _set_state(self, new_state: CircuitState) -> None:
        """Transition to a new state and fire the callback if registered."""
        old_state = self._state
        if old_state == new_state:
            return
        self._state = new_state
        if self.on_state_change:
            self.on_state_change(self.name, old_state, new_state)

    @property
    def failure_count(self) -> int:
        return self._failure_count

    async def call(
        self,
        coro_factory: Callable[[], Coroutine[Any, Any, T]],
        *,
        exclude: tuple[type[BaseException], ...] = (),
    ) -> T:
        """Execute an async callable through the circuit breaker.

        Args:
            coro_factory: A zero-argument callable that returns a coroutine.
            exclude: Exception types that propagate but do not count as a
                failure for this breaker. Use for expected, non-fault
                conditions like rate-limit responses — a throttled provider
                is healthy, just overused, and must not trip the breaker.

        Raises:
            CircuitOpenError: If the circuit is open.
        """
        slot = self.allow_request()

        try:
            result = await coro_factory()
            self._on_success()
            return result
        except (*exclude, anyio.get_cancelled_exc_class()):
            # Excluded or cancelled: propagate uncharged, and free the half-open slot it took.
            self.release_slot(slot)
            raise
        except Exception:
            self._on_failure()
            raise

    def _on_success(self) -> None:
        """Record a successful call."""
        if self._state == CircuitState.HALF_OPEN:
            self._set_state(CircuitState.CLOSED)
        self._failure_count = 0

    def _on_failure(self) -> None:
        """Record a failed call."""
        self._failure_count += 1
        self._last_failure_time = time.monotonic()

        if self._state == CircuitState.HALF_OPEN or self._failure_count >= self.fail_threshold:
            self._set_state(CircuitState.OPEN)

    def allow_request(self) -> int | None:
        """Pre-check for streaming: raise ``CircuitOpenError`` if a request should not proceed.

        Returns the half-open slot the request took, for ``release_slot()``,
        or ``None`` when the circuit is closed.

        Unlike ``call()``, this does not wrap a coroutine — it only validates
        that the circuit allows a new request through.  Pair with
        ``record_success()`` / ``record_failure()`` after the work completes.

        The check and the increment share no ``await``, so concurrent tasks
        (parallel DAG steps) cannot exceed ``half_open_max_calls`` in the
        HALF_OPEN state; a threaded executor would need a lock.
        """
        current_state = self._maybe_transition_to_half_open()
        if current_state == CircuitState.OPEN:
            raise CircuitOpenError(self.name)
        if current_state == CircuitState.HALF_OPEN:
            if self._half_open_calls >= self.half_open_max_calls:
                raise CircuitOpenError(self.name)
            self._half_open_calls += 1
            return self._half_open_period
        return None

    def release_slot(self, slot: int | None) -> None:
        """Give back the slot ``allow_request()`` returned, after an outcome that says nothing.

        A request that took none, or took it in an earlier half-open period,
        frees nothing: the slot in use belongs to another request.
        """
        if slot == self._half_open_period and self._half_open_calls > 0:
            self._half_open_calls -= 1

    def record_success(self) -> None:
        """Record a successful call (deferred feedback for streaming)."""
        self._on_success()

    def record_failure(self) -> None:
        """Record a failed call (deferred feedback for streaming)."""
        self._on_failure()

    def reset(self) -> None:
        """Manually reset the circuit breaker to closed state."""
        self._set_state(CircuitState.CLOSED)
        self._failure_count = 0
        self._half_open_calls = 0
