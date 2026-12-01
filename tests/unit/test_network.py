"""Unit tests for the 50 req/sec High-Throughput Network Engine."""

from __future__ import annotations

import asyncio
import time

from genesis.research.network import NetworkTelemetry, TokenBucketRateLimiter


def test_token_bucket_rate_limiter() -> None:
    async def run() -> None:
        limiter = TokenBucketRateLimiter(target_rps=50.0, burst_capacity=10.0)

        # Rapidly acquire 10 tokens within burst capacity
        start = time.monotonic()
        for _ in range(10):
            await limiter.acquire()
        duration = time.monotonic() - start
        assert duration < 0.15

        # Acquiring the 11th token should require a small wait according to 50 RPS
        await limiter.acquire()
        assert time.monotonic() - start >= 0.01

    asyncio.run(run())


def test_network_telemetry() -> None:
    telemetry = NetworkTelemetry()
    assert telemetry.current_rps == 0.0

    # Record 5 requests
    telemetry.record_request(True, 1024)
    telemetry.record_request(True, 2048)
    telemetry.record_request(False, 0)

    summary = telemetry.get_summary()
    assert summary["total_requests"] == 3
    assert summary["successful_requests"] == 2
    assert summary["failed_requests"] == 1
    assert summary["bytes_transferred"] == 3072
    assert summary["target_rps"] == 50.0
