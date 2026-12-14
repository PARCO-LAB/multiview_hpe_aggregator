"""Per-camera clock alignment for the live runner.

The aggregator works on the message timestamps (the edge node's capture time, in the Jetson's clock), so it needs the
cameras' clocks to agree within a few tens of ms (the edge node's README asks for Chrony). The 2023 aggregator did not
(it took the last message of each camera whatever its timestamp), so a camera whose clock is off would go unnoticed
there and silently drop out here. This puts each camera back on a common clock from the arrival times:

- per camera, lag = min over the last `window_s` of (arrival time - message timestamp): the clock offset plus the
  smallest network delay, robust to jitter (the minimum, not the mean);
- the reference is the median lag of the cameras: the output stays in the clock of the majority of the cameras;
- a camera whose lag differs from the reference by more than `tolerance_ms` gets its timestamps shifted by the
  difference (hysteresis: it stops at half that), so cameras with synchronised clocks are never touched and the live
  output stays identical to the offline one;
- a camera's frames are held back for its first `warmup` messages, until its lag is known.

Offline (recordings) there are no arrival times: offline.py does not use this.
"""
from collections import deque
from dataclasses import dataclass, replace
from typing import Dict, Optional

import numpy as np


@dataclass
class ClockParams:
    tolerance_ms: float = 25.0   # differences below this are left alone (synchronised clocks, network jitter)
    window_s: float = 10.0       # the lag is the minimum over this window (follows slow drifts)
    warmup: int = 15             # messages of a camera before its frames are used


class _Lag:
    """Sliding-window minimum of (arrival - timestamp)."""

    def __init__(self, window_ms):
        self.window_ms = window_ms
        self.q = deque()   # (arrival, lag), lags increasing
        self.n = 0

    def add(self, arrival, lag):
        self.n += 1
        while self.q and self.q[-1][1] >= lag:
            self.q.pop()
        self.q.append((arrival, lag))
        while self.q[0][0] < arrival - self.window_ms:
            self.q.popleft()

    def value(self):
        return self.q[0][1]


class ClockAlign:
    def __init__(self, params: Optional[ClockParams] = None):
        self.p = params or ClockParams()
        self.lags: Dict[str, _Lag] = {}
        self.shift: Dict[str, float] = {}   # ms added to the timestamps of each camera (0 = untouched)

    def observe(self, cam: str, t: float, arrival_ms: float) -> bool:
        """Records a message of `cam` with timestamp t (ms) that arrived at arrival_ms (this machine's clock, ms).
        Returns False while the camera is still warming up (its frames should be held back)."""
        lag = self.lags.get(cam)
        if lag is None:
            lag = self.lags[cam] = _Lag(self.p.window_s * 1000.0)
        lag.add(arrival_ms, arrival_ms - t)
        if lag.n < self.p.warmup:
            return False
        ready = {c: v.value() for c, v in self.lags.items() if v.n >= self.p.warmup}
        ref = float(np.median(list(ready.values())))
        diff = ready[cam] - ref
        old = self.shift.get(cam, 0.0)
        limit = self.p.tolerance_ms / 2 if old else self.p.tolerance_ms
        self.shift[cam] = diff if abs(diff) > limit else 0.0
        return True

    def apply(self, frame, arrival_ms: float):
        """The frame on the common clock, or None while its camera warms up."""
        if not self.observe(frame.cam, frame.t, arrival_ms):
            return None
        s = self.shift.get(frame.cam, 0.0)
        if not s:
            return frame
        t = frame.t + s
        return replace(frame, t=t, detections=[replace(d, t=t) for d in frame.detections])

    def describe(self) -> Dict[str, float]:
        """Shift of the cameras currently corrected (ms)."""
        return {c: round(s, 1) for c, s in self.shift.items() if s}
