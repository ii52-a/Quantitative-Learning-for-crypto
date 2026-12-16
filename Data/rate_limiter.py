"""Process-wide, cancellable pacing for the legacy Binance history adapter."""

import time
from dataclasses import dataclass
from threading import Lock


@dataclass
class RateLimitConfig:
    requests_per_second: float = 4
    min_request_interval: float = 0.05


class RateLimiter:
    def __init__(self, config):
        self.delay = max(1 / config.requests_per_second, config.min_request_interval)
        self.next_request = 0
        self.lock = Lock()

    def cooldown(self, delay):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + delay)

    def wait(self, stop):
        while True:
            if stop and stop():
                raise InterruptedError("已取消")
            with self.lock:
                now = time.monotonic()
                if now >= self.next_request:
                    self.next_request = now + self.delay
                    return
                delay = self.next_request - now
            time.sleep(min(0.1, delay))


_global_rate_limiter = None
_lock = Lock()


def shared():
    global _global_rate_limiter
    with _lock:
        if _global_rate_limiter is None:
            _global_rate_limiter = RateLimiter(RateLimitConfig())
        return _global_rate_limiter
