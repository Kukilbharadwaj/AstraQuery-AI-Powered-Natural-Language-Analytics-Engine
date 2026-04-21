"""Resilience utilities for LLM calls and external operations.

Provides retry-with-backoff, timeout wrapper, and a simple circuit
breaker so that transient Groq API failures do not crash the pipeline.
"""

import functools
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

logger = logging.getLogger("pipeline.resilience")


class CircuitOpen(Exception):
    """Raised when the circuit breaker is in OPEN state."""


class CircuitBreaker:
    """Simple circuit breaker: opens after ``failure_threshold`` consecutive
    failures and half-opens after ``cooldown_seconds``."""

    def __init__(self, failure_threshold: int = 5, cooldown_seconds: float = 60.0):
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._consecutive_failures = 0
        self._last_failure_time: float | None = None
        self._lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        with self._lock:
            if self._consecutive_failures < self._failure_threshold:
                return False
            if self._last_failure_time and (time.time() - self._last_failure_time) >= self._cooldown:
                return False  # half-open
            return True

    def record_success(self) -> None:
        with self._lock:
            self._consecutive_failures = 0

    def record_failure(self) -> None:
        with self._lock:
            self._consecutive_failures += 1
            self._last_failure_time = time.time()


# Module-level circuit breaker for all LLM operations
_llm_circuit = CircuitBreaker(failure_threshold=5, cooldown_seconds=60.0)


def retry_with_backoff(
    max_retries: int = 3,
    backoff_factor: float = 2.0,
    retryable_exceptions: tuple = (Exception,),
):
    """Decorator that retries a function with exponential backoff.

    Parameters
    ----------
    max_retries:
        Maximum number of retry attempts (excluding the first call).
    backoff_factor:
        Multiplier for wait time between retries.
    retryable_exceptions:
        Tuple of exception types that should trigger a retry.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if _llm_circuit.is_open:
                raise CircuitOpen(
                    "LLM circuit breaker is OPEN — too many consecutive failures. "
                    "Waiting for cooldown before retrying."
                )

            last_exc = None
            for attempt in range(max_retries + 1):
                try:
                    result = fn(*args, **kwargs)
                    _llm_circuit.record_success()
                    return result
                except retryable_exceptions as exc:
                    last_exc = exc
                    _llm_circuit.record_failure()
                    if attempt < max_retries:
                        wait = backoff_factor ** attempt
                        logger.warning(
                            "Retry %d/%d for %s after error: %s (waiting %.1fs)",
                            attempt + 1,
                            max_retries,
                            fn.__qualname__,
                            exc,
                            wait,
                        )
                        time.sleep(wait)
                    else:
                        logger.error(
                            "All %d retries exhausted for %s: %s",
                            max_retries,
                            fn.__qualname__,
                            exc,
                        )
            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator


def with_timeout(timeout_seconds: float = 30.0):
    """Decorator that enforces a wall-clock timeout on a function.

    Uses a thread pool internally so that the calling thread is not
    blocked beyond ``timeout_seconds``.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(fn, *args, **kwargs)
                try:
                    return future.result(timeout=timeout_seconds)
                except FuturesTimeoutError:
                    raise TimeoutError(
                        f"{fn.__qualname__} timed out after {timeout_seconds}s"
                    ) from None

        return wrapper

    return decorator
