"""OpenPTrack multi-view fusion of 3D skeletons (Carraro, Munaro, Burke, Menegatti 2018, arXiv:1710.06235).

Input: the 3D skeletons of every camera (kind 3d, world frame, COCO 17); the 12 joints of common.JOINTS are used.
Per tick, cameras are processed one at a time in index order. For each camera, its detections are associated to the
tracks (Algorithm 1 of the paper: Mahalanobis distance between the centroids, Hungarian assignment, gate), the associated
tracks are updated, the other detections start new tracks. A track not updated for TIMEOUT seconds is removed.
Each joint has its own Unscented Kalman filter (constant velocity, 3D position); a further filter tracks the centroid
(K_im in the paper), which is the one used by the association. The output is the position of the joints of the
tracks updated in the tick; the others are predicted and kept until they are old, but not published.

Choices (the paper gives the structure; where it gives no number, the upstream open_ptrack_v2 defaults are used, commit
03a150d, tracking/apps/skeleton_tracker_node.cpp and tracking/src/kalman_filter3d.cpp):
- Motion: constant velocity, state [x y z vx vy vz], white acceleration noise of variance ACC_VAR = 1.0 (upstream
  `acceleration_variance`), Q = q G G^T with G = [dt^2/2 I; dt I] as in kalman_filter3d.cpp.
- Measurement noise R = POS_VAR I, the same for every camera: the paper gives neither a value nor a noise per camera.
  --noise lab (default): 0.05 m^2, of the implementation the lab already used on Panoptic. --noise upstream:
  (2*0.06)^2/12 m^2 (`voxel_size` 0.06, `position_variance_weight` 1), saved as openptrack-upstream: 3.5 cm is less than
  the cameras differ from each other, and most people get several tracks (F1 21% against 93% on dev_haggling).
- Initial covariance: position POS_VAR, velocity P0_VEL = 100 (m/s)^2 (unknown velocity; as the lab's OpenPTrack.py).
- Unscented transform: scaled sigma points with alpha = 0.1, beta = 2, kappa = -1 (the lab's filterpy setting). The
  models are linear, so the UKF is the Kalman filter whatever these values: they do not change the result.
- Gate eps = chi2 with 3 degrees of freedom at probability 0.9 = 6.2515 (upstream `gate_distance_probability` 0.9). The
  paper's threshold is not given in the text.
- Association cost: z~ = z_k - z_hat, where z_k is the centroid posterior with the detection and z_hat the prediction;
  C = z~^T S^-1 z~, S = predicted position covariance of the centroid filter (the paper's Sigma_t(K_im)). Assignment on
  the rectangular matrix (Hungarian), then the pairs with C < eps are kept.
- Centroid: the paper uses the chest joint, or a weighted mean of its neighbours when the chest is not valid. COCO has
  no chest: the centroid is the mean of the valid shoulders and hips (the neighbours, equal weights); if none is
  valid, the mean of the valid joints. The neck is not used.
- Lifetime: a track not updated for TIMEOUT = 3.6 s is removed (upstream `sec_before_old`). The paper does not say.
- A detection is used with at least MIN_JOINTS = 4 valid joints of the 12 (the lab's processable()). Its detector
  score is not used (the paper does not use one; the upstream likelihood term is not in the paper).
- Time: dt from the scene times (Scene.t). All tracks are predicted to the tick time once, then the cameras update them
  one by one, so a second camera in the same tick sees the tracks already updated by the first one.
- Segments: a new segment starts with no tracks. Ids are not reused.
- Not implemented: the upstream visibility states, the 2D detections, the track validation (sec_before_fake), the
  upstream combined detector+motion likelihood (not in the paper).

Only numpy and scipy (no filterpy). Ground truth is never read. Time is the method only (no loading, no writing).

Usage: <python> bench/paper/methods/openptrack.py <scene> --net <net> --kind 3d [--cameras all|k1+k2] [--max-ticks N]
A partial run (--max-ticks) is saved with suffix -tN in the camera field, so that it does not overwrite a full run.
"""
import argparse
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):   # one thread, as multip_aggregator.py
    os.environ.setdefault(_v, '1')

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

METHOD = 'openptrack'
JOINT_IDX = list(range(5, 17))        # COCO 5..16 = the 12 joints of common.JOINTS, in the same order
TORSO = [0, 1, 6, 7]                  # positions in JOINTS: left/right shoulder, left/right hip
ACC_VAR = 1.0                         # (m/s^2)^2, upstream acceleration_variance
POS_VAR = (2 * 0.06) ** 2 / 12        # m^2, upstream voxel_size 0.06, position_variance_weight 1
P0_VEL = 100.0                        # (m/s)^2, unknown initial velocity
GATE = 6.251462635371571              # chi2(3 dof) at probability 0.9
TIMEOUT = 3.6                         # s, upstream sec_before_old
MIN_JOINTS = 4
ALPHA, BETA, KAPPA = 0.1, 2.0, -1.0


def _sigma_weights(n):
    lam = ALPHA ** 2 * (n + KAPPA) - n
    c = n + lam
    wm = np.full(2 * n + 1, 0.5 / c)
    wm[0] = lam / c
    wc = wm.copy()
    wc[0] += 1 - ALPHA ** 2 + BETA
    return c, wm, wc


C_SCALE, WM, WC = _sigma_weights(6)
H = np.eye(3, 6)                      # the measurement is the 3D position
R = POS_VAR * np.eye(3)


def sigma_points(x, P):
    S = np.linalg.cholesky(C_SCALE * P)                     # S S^T = c P
    return np.vstack([x, x + S.T, x - S.T])                 # 13 x 6


def ukf_predict(x, P, F, Q):
    X = sigma_points(x, P) @ F.T
    m = WM @ X
    D = X - m
    return m, (WC[:, None] * D).T @ D + Q


def ukf_update(x, P, z):
    """Posterior of the state given the measurement z (3,). Returns (mean, covariance)."""
    X = sigma_points(x, P)
    Z = X @ H.T
    zh = WM @ Z
    dz = Z - zh
    m = WM @ X
    dx = X - m
    S = (WC[:, None] * dz).T @ dz + R
    K = ((WC[:, None] * dx).T @ dz) @ np.linalg.inv(S)
    Pbar = (WC[:, None] * dx).T @ dx
    return m + K @ (z - zh), Pbar - K @ S @ K.T


class JointFilter:
    """Unscented Kalman filter of one 3D point, constant velocity."""

    def __init__(self, z):
        self.x = np.r_[z, np.zeros(3)]
        self.P = np.diag([POS_VAR] * 3 + [P0_VEL] * 3)

    def predict(self, dt):
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        G = np.vstack([dt * dt / 2 * np.eye(3), dt * np.eye(3)])
        self.x, self.P = ukf_predict(self.x, self.P, F, ACC_VAR * G @ G.T)

    def posterior_position(self, z):
        return ukf_update(self.x, self.P, z)[0][:3]

    def update(self, z):
        self.x, self.P = ukf_update(self.x, self.P, z)


def pose_of(kp):
    """kp: M x 17 x 3 -> the 12 joints (M x 12 x 3) and their validity (M x 12)."""
    p = kp[:, JOINT_IDX]
    return p, np.isfinite(p).all(-1)


def centroid_of(p, ok):
    torso = ok[TORSO]
    if torso.any():
        return p[TORSO][torso].mean(0)
    return p[ok].mean(0)


class Track:
    def __init__(self, tid, t, p, ok):
        self.id, self.t, self.seen = tid, t, t
        self.centroid = JointFilter(centroid_of(p, ok))
        self.joints = [JointFilter(p[j]) if ok[j] else None for j in range(len(ok))]

    def advance(self, t):
        dt = t - self.t
        if dt > 0:
            self.centroid.predict(dt)
            for f in self.joints:
                if f is not None:
                    f.predict(dt)
            self.t = t

    def update(self, p, ok, t):
        self.centroid.update(centroid_of(p, ok))
        for j in np.flatnonzero(ok):
            if self.joints[j] is None:
                self.joints[j] = JointFilter(p[j])
            else:
                self.joints[j].update(p[j])
        self.seen = t

    def pose(self):
        return np.array([f.x[:3] if f is not None else np.full(3, np.nan) for f in self.joints])


def run(scene, snaps, max_ticks):
    """Returns the frames: for every tick, a list of (id, 12 x 3)."""
    tracks, frames, next_id = [], [], 0
    times = scene.t / 1000.0
    for t in range(min(len(scene), max_ticks)):
        if t and scene.segment[t] != scene.segment[t - 1]:
            tracks = []
        now = times[t]
        for tr in tracks:
            tr.advance(now)
        for c in sorted(snaps[t]):                          # one camera at a time, in camera order
            dets = []
            for kp in snaps[t][c]:
                p, ok = pose_of(kp[None])
                if ok[0].sum() >= MIN_JOINTS:
                    dets.append((p[0], ok[0]))
            if not dets:
                continue
            C = np.full((len(dets), len(tracks)), 1e9)
            if tracks:
                cents = [centroid_of(p, ok) for p, ok in dets]
                for j, tr in enumerate(tracks):
                    Si = np.linalg.inv(tr.centroid.P[:3, :3])
                    zhat = tr.centroid.x[:3]
                    for i, z in enumerate(cents):
                        d = tr.centroid.posterior_position(z) - zhat
                        C[i, j] = d @ Si @ d
            matched = set()
            if tracks:
                for i, j in zip(*linear_sum_assignment(C)):
                    if C[i, j] < GATE:
                        tracks[j].update(*dets[i], now)
                        matched.add(i)
            for i, (p, ok) in enumerate(dets):
                if i not in matched:
                    tracks.append(Track(next_id, now, p, ok))
                    next_id += 1
        tracks = [tr for tr in tracks if now - tr.seen <= TIMEOUT]
        frames.append([(tr.id, tr.pose()) for tr in tracks if tr.seen == now])     # a prediction alone is not published
    return frames


def main():
    ap = argparse.ArgumentParser(description='OpenPTrack multi-view fusion of 3D skeletons')
    ap.add_argument('scene')
    ap.add_argument('--net', required=True)
    ap.add_argument('--kind', default='3d', choices=['2d', '3d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--max-ticks', type=int, default=0)
    ap.add_argument('--noise', default='lab', choices=['lab', 'upstream'])
    a = ap.parse_args()
    if a.kind != '3d':
        raise SystemExit('openptrack takes the 3D skeletons of each camera: use --kind 3d')
    global POS_VAR, R
    if a.noise == 'lab':
        POS_VAR = 0.05
        R = POS_VAR * np.eye(3)
    scene = common.Scene(a.scene)
    snaps = scene.snapshots(a.net, '3d', a.cameras)          # loading: not timed
    max_ticks = a.max_ticks or len(scene)
    t0 = time.perf_counter()
    frames = run(scene, snaps, max_ticks)
    seconds = time.perf_counter() - t0
    cams = a.cameras + ('-t%d' % max_ticks if a.max_ticks else '')
    common.save_result(a.scene, METHOD + ('' if a.noise == 'lab' else '-upstream'), a.net, a.kind, cams, frames, seconds)
    people = sum(len(f) for f in frames)
    print('%s %s %s cameras=%s ticks=%d track-frames=%d time=%.2fs (%.1f ms/tick)' % (
        METHOD, a.scene, a.net, cams, len(frames), people, seconds, 1000 * seconds / max(len(frames), 1)))


if __name__ == '__main__':
    main()
