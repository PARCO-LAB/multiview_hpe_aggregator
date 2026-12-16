"""Per-person temporal state: position and velocity of each joint, filtered.

Filters (`TrackParams.filter`):
- `none`: the output is the last fused measurement; the velocity (finite differences, smoothed) is only used to
  predict for association;
- `ema`: exponential moving average of the position, `alpha` = weight of the new measurement;
- `kalman`: constant-velocity Kalman filter per joint and axis (white-acceleration noise `q`, measurement sigma
  `r` / sqrt(views)).
"""
from dataclasses import dataclass

import numpy as np

from .joints import N_EXTRA, N_JOINTS


@dataclass
class TrackParams:
    filter: str = 'none'
    alpha: float = 0.6         # ema
    q: float = 30.0            # kalman: acceleration spectral density, m^2/s^3
    r: float = 0.04            # kalman: measurement sigma of one view, m
    vel_smooth: float = 0.5    # none/ema: weight of the new finite-difference velocity
    max_speed: float = 6.0     # m/s, clamps the velocity used for prediction
    joint_hold_ms: float = 200.0  # a joint not measured for longer is output as NaN


class Track:
    _next_id = 0

    def __init__(self, t: float, z: np.ndarray, n: np.ndarray, p: TrackParams):
        self.id = Track._next_id
        Track._next_id += 1
        self.p = p
        self.t = t                      # time of the state (ms)
        self.t_first = t
        self.t_update = t               # last time it got a measurement
        self.hits = 1
        self.pos = z.copy()
        self.vel = np.zeros((N_JOINTS, 3))
        self.seen = np.where(np.isfinite(z[:, 0]), t, -np.inf)  # last measurement time per joint
        self.P = np.zeros((N_JOINTS, 2, 2))
        self.P[:, 0, 0] = p.r ** 2
        self.P[:, 1, 1] = 1.0
        self.cams = set()
        self._v = None
        self.body = None                # fusion.method = body: the person's SMPL-X parameters (body/fit.py)
        # joints.EXTRA keypoints (only for the SMPL-X fit): last fused value, not filtered
        self.ext = np.full((N_EXTRA, 3), np.nan)
        self.ext_seen = np.full(N_EXTRA, -np.inf)

    @classmethod
    def reset_ids(cls):
        cls._next_id = 0

    def predict(self, t: float) -> np.ndarray:
        """Positions extrapolated to t (ms), without changing the state."""
        dt = (t - self.t) / 1000.0
        return self.pos + self._vel() * dt

    def _vel(self) -> np.ndarray:
        """Velocity used to predict (NaN = 0, clamped to max_speed); cached until the next update."""
        if self._v is None:
            v = np.nan_to_num(self.vel)
            s = np.linalg.norm(v, axis=1, keepdims=True)
            self._v = np.where(s > self.p.max_speed, v * self.p.max_speed / np.maximum(s, 1e-9), v)
        return self._v

    def update(self, t: float, z: np.ndarray, n: np.ndarray) -> None:
        self._v = None
        dt = max((t - self.t) / 1000.0, 1e-3)
        meas = np.isfinite(z[:, 0])
        new = meas & ~np.isfinite(self.pos[:, 0])
        # joints never seen (or lost) restart from the measurement
        self.pos[new] = z[new]
        self.vel[new] = 0.0
        self.P[new] = np.diag([self.p.r ** 2, 1.0])
        old = meas & ~new
        f = self.p.filter
        if f == 'kalman':
            F = np.array([[1.0, dt], [0.0, 1.0]])
            Q = self.p.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
            # predict every joint (also unmeasured: they coast)
            self.pos = self.pos + np.nan_to_num(self.vel) * dt
            self.P = F @ self.P @ F.T + Q
            if old.any():
                R = self.p.r ** 2 / np.maximum(n[old], 1)
                S = self.P[old, 0, 0] + R
                K = self.P[old, :, 0] / S[:, None]                  # (m, 2)
                innov = z[old] - self.pos[old]                       # (m, 3)
                self.pos[old] += K[:, 0:1] * innov
                self.vel[old] += K[:, 1:2] * innov
                I_KH = np.eye(2)[None] - K[:, :, None] * np.array([1.0, 0.0])[None, None, :]
                self.P[old] = I_KH @ self.P[old]
        else:
            prev = self.pos.copy()
            if f == 'ema':
                self.pos[old] = self.p.alpha * z[old] + (1 - self.p.alpha) * (prev[old] + self.vel[old] * dt)
            elif f == 'none':
                self.pos[old] = z[old]
            else:
                raise ValueError('unknown filter %r' % f)
            v = (self.pos[old] - prev[old]) / dt
            self.vel[old] = self.p.vel_smooth * v + (1 - self.p.vel_smooth) * self.vel[old]
        self.seen[meas] = t
        self.t = t
        self.t_update = t
        self.hits += 1
        # forget joints not seen for too long
        lost = (t - self.seen) > self.p.joint_hold_ms
        self.pos[lost] = np.nan
        self.vel[lost] = 0.0

    def update_body(self, t: float, z: np.ndarray, n: np.ndarray, ext: np.ndarray, new: bool = False) -> None:
        """fusion.method = body: the state is the fitted skeleton z (every joint defined); n = views per joint (a
        joint is `seen` only when some view measured it). `new`: the track was just created from z itself."""
        self._v = None
        if not new:
            dt = max((t - self.t) / 1000.0, 1e-3)
            ok = np.isfinite(self.pos[:, 0]) & np.isfinite(z[:, 0])
            v = np.zeros_like(z)
            v[ok] = (z[ok] - self.pos[ok]) / dt
            self.vel[ok] = self.p.vel_smooth * v[ok] + (1 - self.p.vel_smooth) * self.vel[ok]
            self.vel[~ok] = 0.0
            self.hits += 1
        self.pos = z.copy()
        meas = n > 0
        self.seen[meas] = t
        self.t = t
        self.t_update = t
        self.ext = ext.copy()
        self.ext_seen[:] = t

    def update_extra(self, t: float, z: np.ndarray) -> None:
        meas = np.isfinite(z[:, 0])
        self.ext[meas] = z[meas]
        self.ext_seen[meas] = t
        self.ext[(t - self.ext_seen) > self.p.joint_hold_ms] = np.nan

    def output(self, t: float) -> np.ndarray:
        out = self.predict(t) if self.p.filter == 'kalman' else self.pos.copy()
        out[(t - self.seen) > self.p.joint_hold_ms] = np.nan
        return out
