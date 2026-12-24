import os
import ctypes
import numpy as np
from collections import deque


class AdaptiveBudget:

    def __init__(self):

        self.slo_ms = float(os.getenv("ORION_SLO_MS", "15"))

        self.threshold = int(
            os.getenv("ORION_INITIAL_DEPTH_NS", "250000")
        )

        self.min_threshold = 50000
        self.max_threshold = 4000000

        self.increase_step = 250000
        self.decrease_factor = 0.5

        self.window = deque(maxlen=100)
        self.mode = os.getenv("ORION_CONTROLLER", "v1")

        if self.mode in ("v2", "v3"):
            self.update_interval = 100
            self.increase_limit = self.slo_ms * 0.8
            self.decrease_limit = self.slo_ms * 0.9
        else:
            self.update_interval = 25
            self.increase_limit = self.slo_ms * 0.9
            self.decrease_limit = self.slo_ms

        self.samples = 0

        self.scheduler = ctypes.CDLL(
            "/root/orion/src/scheduler/scheduler_eval.so"
        )

        self.set_threshold = self.scheduler.orion_set_be_duration_ns
        self.set_threshold.argtypes = [ctypes.c_int]
        self.set_threshold.restype = None

        self.history = []

        self.arrivals = deque(maxlen=26)
        self.regime = "unknown"
        self.last_control = 0

    def record_v3(self, previous, rate, p99, reason):

        self.set_threshold(self.threshold)

        self.history.append({
            "request_count": self.samples,
            "p99_ms": p99,
            "old_threshold_us": previous / 1000,
            "threshold_us": self.threshold / 1000,
            "estimated_rps": rate,
            "regime": self.regime,
            "reason": reason
        })

        print(
            f"[ADAPTIVE V3] Requests={self.samples}, "
            f"RPS={rate:.1f}, "
            f"Mode={self.regime}, "
            f"Threshold={previous/1000:.0f}"
            f"->{self.threshold/1000:.0f}us"
        )

    def observe_v3(self, latency_ms, arrival_time):

        self.samples += 1
        self.arrivals.append(arrival_time)

        if len(self.arrivals) < 26:
            self.window.append(latency_ms)
            return

        elapsed = self.arrivals[-1] - self.arrivals[0]

        if elapsed <= 0:
            self.window.append(latency_ms)
            return

        rate = 25.0 / elapsed

        previous = self.threshold
        new_regime = self.regime

        if rate >= 90:
            new_regime = "high"
        elif rate <= 70:
            new_regime = "low"

        if new_regime != self.regime:

            p99 = float(np.percentile(self.window, 99)) if self.window else latency_ms

            self.regime = new_regime

            if new_regime == "high":
                self.threshold = self.min_threshold
            elif new_regime == "low":
                self.threshold = 1000000

            self.window.clear()
            self.last_control = self.samples

            self.record_v3(previous, rate, p99, "load_change")

        self.window.append(latency_ms)

        if len(self.window) < 100:
            return

        if self.samples - self.last_control < 100:
            return

        self.last_control = self.samples

        p99 = float(np.percentile(self.window, 99))
        previous = self.threshold

        if self.regime == "high":
            self.threshold = self.min_threshold

        elif p99 > self.decrease_limit:
            self.threshold = max(
                self.min_threshold,
                int(self.threshold * self.decrease_factor)
            )

        elif p99 < self.increase_limit:
            self.threshold = min(
                self.max_threshold,
                self.threshold + self.increase_step
            )

        self.record_v3(previous, rate, p99, "latency_feedback")

    def observe(self, latency_ms, arrival_time=None):

        if self.mode == "v3":
            self.observe_v3(latency_ms, arrival_time)
            return

        self.window.append(latency_ms)
        self.samples += 1

        if len(self.window) < self.window.maxlen:
            return

        if self.samples % self.update_interval != 0:
            return

        p99 = float(np.percentile(self.window, 99))

        previous = self.threshold

        if p99 > self.decrease_limit:

            self.threshold = max(
                self.min_threshold,
                int(self.threshold * self.decrease_factor)
            )

        elif p99 < self.increase_limit:

            self.threshold = min(
                self.max_threshold,
                self.threshold + self.increase_step
            )

        self.set_threshold(self.threshold)

        self.history.append({
            "request_count": self.samples,
            "p99_ms": p99,
            "old_threshold_us": previous / 1000,
            "threshold_us": self.threshold / 1000
        })

        print(
            f"[ADAPTIVE] Requests={self.samples}, "
            f"P99={p99:.3f}ms, "
            f"Threshold={previous/1000:.0f}"
            f"->{self.threshold/1000:.0f}us"
        )
