from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from mistralai_vibe_local_harness.vibe.adapters import _retry
from mistralai_vibe_local_harness.vibe.adapters._provider_failure import (
    ProviderStreamError,
)


class FakeClock:
    """A monotonic clock the attempts advance by simulating their runtime."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fake_time(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    clock = FakeClock()
    monkeypatch.setattr(_retry, "time", SimpleNamespace(monotonic=clock.monotonic))
    return clock


@pytest.fixture
def fake_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the retry module's sleep so waits do not run on the wall clock."""
    delays: list[float] = []

    async def record_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(
        _retry,
        "asyncio",
        SimpleNamespace(CancelledError=asyncio.CancelledError, sleep=record_sleep),
    )
    return delays


def edge_proxy_520() -> ProviderStreamError:
    return ProviderStreamError(
        "520: the origin returned something the edge proxy cannot relay", 520
    )


@pytest.mark.asyncio
async def test_long_failed_attempt_is_retried_within_fresh_budget(
    fake_time: FakeClock, fake_sleep: list[float]
) -> None:
    attempts: list[int] = []

    async def attempt(_: _retry.ProviderAttempt) -> str:
        attempts.append(len(attempts))
        if len(attempts) == 1:
            # A long streaming completion that the edge proxy fails at its end,
            # after the whole retry budget would have elapsed since call start.
            fake_time.advance(400.0)
            raise edge_proxy_520()
        return "recovered"

    result = await _retry.call_with_retries(
        attempt, max_elapsed_time_s=300.0, notices=_retry.RetryNotices(None)
    )

    assert result == "recovered"
    assert len(attempts) == 2
    assert fake_sleep, "the retry waited before its next attempt"


@pytest.mark.asyncio
async def test_budget_bounds_retrying_after_the_first_failure(
    fake_time: FakeClock, fake_sleep: list[float]
) -> None:
    attempts: list[int] = []

    async def attempt(_: _retry.ProviderAttempt) -> str:
        attempts.append(len(attempts))
        if len(attempts) == 1:
            raise edge_proxy_520()
        fake_time.advance(400.0)
        raise edge_proxy_520()

    with pytest.raises(ProviderStreamError):
        await _retry.call_with_retries(
            attempt, max_elapsed_time_s=300.0, notices=_retry.RetryNotices(None)
        )

    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_zero_budget_disables_retries(
    fake_time: FakeClock, fake_sleep: list[float]
) -> None:
    attempts = 0

    async def attempt(_: _retry.ProviderAttempt) -> str:
        nonlocal attempts
        attempts += 1
        raise edge_proxy_520()

    with pytest.raises(ProviderStreamError):
        await _retry.call_with_retries(
            attempt, max_elapsed_time_s=0.0, notices=_retry.RetryNotices(None)
        )

    assert attempts == 1


@pytest.mark.asyncio
async def test_non_retryable_status_is_not_retried(
    fake_time: FakeClock, fake_sleep: list[float]
) -> None:
    attempts = 0

    async def attempt(_: _retry.ProviderAttempt) -> str:
        nonlocal attempts
        attempts += 1
        raise ProviderStreamError("Unauthorized", 401)

    with pytest.raises(ProviderStreamError):
        await _retry.call_with_retries(
            attempt, max_elapsed_time_s=300.0, notices=_retry.RetryNotices(None)
        )

    assert attempts == 1


@pytest.mark.asyncio
async def test_retry_announces_the_failure_category(
    fake_time: FakeClock, fake_sleep: list[float]
) -> None:
    retries: list[_retry.ProviderRetry] = []

    async def observer(retry: _retry.ProviderRetry | None) -> None:
        if retry is not None:
            retries.append(retry)

    async def attempt(_: _retry.ProviderAttempt) -> str:
        if not retries:
            raise edge_proxy_520()
        return "recovered"

    notices = _retry.RetryNotices(observer)
    result = await _retry.call_with_retries(
        attempt, max_elapsed_time_s=300.0, notices=notices
    )

    assert result == "recovered"
    assert [(retry.category, retry.detail) for retry in retries] == [
        ("server_error", "HTTP 520")
    ]
