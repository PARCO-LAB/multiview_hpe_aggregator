"""Skeleton fit per tracked person: multi-view fusion and SMPL-X IK as one constrained problem (solver.py).

Used by the aggregator with `fusion.method = body` (needs the SMPL-X model, `smplx-model`). Per step and person:
1. the views of the person (the detections the association gave it, moved to the step time) become keypoint
   measurements with RGB-D information matrices (`fusion.lat`, `dep0`, `dep2`, the same noise model as the `ray`
   fusion, plus `body.model_sigma` for the keypoint/joint mismatch);
2. the pose is predicted from the previous two steps (constant velocity) and refined by `body.iters` SQP iterations
   with bone lengths fixed by the person's shape, joint limits, angular velocity/acceleration limits and
   self-collision (model.py);
3. a new person (or one lost for longer than `body.reinit_ms`) starts from the closed-form IK of the edge node
   (smplx/ik_numba.py) on the fused keypoints, then `body.init_iters` iterations without the velocity limits.
The shape (first 10 betas) is fitted on the median limb lengths of the fused keypoints, every `shape_every` steps.
The output keypoints are the model's, so the 18-joint skeleton always has the person's bone lengths and a pose
within the joint limits; the SMPL-X parameters come from the same solution.
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..joints import J as LJ, N_EXTRA, N_JOINTS
from . import solver as S
from .model import (AXES, KEYPOINTS, ND, NJ, BodyModel, L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER,
                    L_WRIST, NECK, HEAD, R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)


@dataclass
class BodyParams:
    iters: int = 3              # SQP iterations per step
    init_iters: int = 8         # SQP iterations for a new person
    model_sigma: float = 0.02   # m, keypoint vs model joint mismatch, added to the camera noise
    cauchy: float = 3.0         # robust weight scale (Mahalanobis units): views farther than this from the model fade
    prior_rot: float = 11.0     # weight of the constant-velocity prior, 1 / (0.3 rad)^2 per step
    prior_pos: float = 44.0     # 1 / (0.15 m)^2 per step
    trust_rot: float = 1.0      # rad, max change per SQP iteration
    trust_pos: float = 0.5      # m
    collisions: bool = True
    coll_scale: float = 0.8     # capsules may overlap by 20% of their radii (soft tissue)
    coll_margin: float = 0.05   # m, capsule pairs closer than the limit plus this enter the QP
    reinit_ms: float = 400.0    # a person not fitted for longer restarts from the closed-form IK
    shape_every: int = 15
    bone_history: int = 90
    min_weight: float = 0.5     # a view counts as measuring a keypoint if its final robust weight is above this
    vel_scale: float = 1.0      # multiplies the velocity limits of model.py (inf: none)
    acc_scale: float = 1.0      # multiplies the acceleration limits
    prior: str = ''             # body_prior.npz learned from AMASS (prior.py; research only, loaded from a path)
    prior_weight: float = 1.0   # weight of its pose term (1: the mixture's -log-likelihood as it is)
    prior_tau: float = 0.0      # Mahalanobis radius inside which the pose term is zero (0: plain Gaussian)
    prior_limits: bool = True   # with a prior: its learned speed / acceleration limits replace model.py's
    hand_prior: str = ''        # hand_prior.npz (prior.py hands-train): hand pose predicted from the body (not measured)
    kalman: bool = False        # constant-velocity Kalman filter of the fitted pose (solver.kalman_step), as COMETH
    kf_q_rot: float = 30.0      # white-acceleration spectral density of the rotations, rad^2/s^3 (tuned: only the
                                # ratio q / kf_r matters; 30 = -44% jitter for +0.18 cm MPJPE on the benches)
    kf_q_pos: float = 1.0       # of the pelvis translation, m^2/s^3
    kf_r: float = 1.0           # scale of the measurement variances (from the fit's data term information)
    kf_damp: float = 1.0        # rad^-2 added to that information: a degree of freedom no view sees has variance ~1


# limbs used for the shape (keypoint pair = SMPL-X joint pair)
SHAPE_LIMBS = [(L_SHOULDER, L_ELBOW), (R_SHOULDER, R_ELBOW), (L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST),
               (L_HIP, L_KNEE), (R_HIP, R_KNEE), (L_KNEE, L_ANKLE), (R_KNEE, R_ANKLE)]
_KP_OF_JOINT = {L_SHOULDER: 'left_shoulder', R_SHOULDER: 'right_shoulder', L_ELBOW: 'left_elbow',
                R_ELBOW: 'right_elbow', L_WRIST: 'left_wrist', R_WRIST: 'right_wrist', L_HIP: 'left_hip',
                R_HIP: 'right_hip', L_KNEE: 'left_knee', R_KNEE: 'right_knee', L_ANKLE: 'left_ankle',
                R_ANKLE: 'right_ankle'}
_LIMB_KP = np.array([[KEYPOINTS.index(_KP_OF_JOINT[a]), KEYPOINTS.index(_KP_OF_JOINT[b])] for a, b in SHAPE_LIMBS])


def axes_coordinates(R, axes, n, lo, hi, iters: int = 20):
    """Coordinates (3,) of an AXES joint (n axes) whose rotation is closest to R, within [lo, hi] (projected
    Gauss-Newton on the rotation error, from the projection of R's rotation vector on the axes)."""
    q = np.zeros(3)
    v = S.rot_log(R)
    for i in range(n):
        q[i] = v @ axes[i]
    q[:n] = np.clip(q[:n], lo[:n], hi[:n])
    for _ in range(iters):
        err = S.rot_log(S.axes_rot(axes, n, q).T @ R)
        J = np.zeros((3, n))
        for i in range(n):
            dq = q.copy()
            dq[i] += 1e-6
            J[:, i] = (S.rot_log(S.axes_rot(axes, n, dq).T @ R) - err) / -1e-6
        step = np.linalg.lstsq(J, err, rcond=None)[0]
        q[:n] = np.clip(q[:n] + step, lo[:n], hi[:n])
        if np.abs(step).max() < 1e-7:
            break
    return q


class _State:
    def __init__(self, model: BodyModel, history: int):
        self.betas = np.zeros(model.num_betas)
        self.arrays = model.arrays(self.betas)
        self.bones = [deque(maxlen=history) for _ in SHAPE_LIMBS]
        self.n = 0
        self.R = None                 # pose: local rotations (22,3,3), AXES coordinates (22,3), pelvis (3,)
        self.theta = None
        self.t = None
        self.prev = None              # previous pose (R, theta, t) and its step time
        self.t_ms = None
        self.aprev = np.zeros(ND)     # displacement over the previous step
        self.dt_prev = 0.0
        self.has_aprev = False
        self.kf = None                # Kalman state: filtered pose (R, theta, t), velocity (ND), covariances (ND,2,2)


class Prior:
    """The learned prior (prior.py train): pose mixture and speed / acceleration limits."""

    def __init__(self, path: str = ''):
        self.mean = np.zeros((0, ND - 6))
        self.prec = np.zeros((0, ND - 6, ND - 6))
        self.const = np.zeros(0)
        self.vel = self.acc = None
        if path:
            d = np.load(path)
            if int(d['nd']) != ND:
                raise ValueError('%s: prior for %d degrees of freedom, the model has %d' % (path, int(d['nd']), ND))
            self.mean = np.ascontiguousarray(d['mean'], dtype=np.float64)
            self.prec = np.ascontiguousarray(d['prec'], dtype=np.float64)
            self.const = np.ascontiguousarray(d['const'], dtype=np.float64)
            self.const -= self.const.min()
            self.vel = np.asarray(d['vel'], dtype=np.float64)
            self.acc = np.asarray(d['acc'], dtype=np.float64)


class HandPrior:
    """Hand pose (90: left then right, relative to the flat hand) from the 32 pose coordinates and their velocities:
    the MLP (or linear map) of prior.py hands-train. Without a file: the hands stay flat (zeros), as before."""

    def __init__(self, path: str = ''):
        self.layers = []
        if path:
            d = np.load(path)
            self.mu, self.sd, self.vmax = d['mu'], d['sd'], float(d['vmax'])
            self.layers = [(d['W%d' % i], d['b%d' % i]) for i in range(int(d['nlayers']))]

    def __call__(self, q: np.ndarray, v: np.ndarray) -> Optional[np.ndarray]:
        if not self.layers:
            return None
        x = (np.concatenate([q, np.clip(v, -self.vmax, self.vmax)]) - self.mu) / self.sd
        for i, (W, b) in enumerate(self.layers):
            x = x @ W + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0.0)   # relu (sklearn MLPRegressor)
        return x


def _args(a, p, prior: Prior):
    vel, acc = a.vel, a.acc
    if p.prior_limits and prior.vel is not None:
        vel, acc = prior.vel, prior.acc
    w = p.prior_weight if len(prior.const) else 0.0
    return (a.rest, a.kind, a.dof, a.nax, a.axes, a.hinge_lo, a.hinge_hi, a.kp_frame, a.kp_off, a.cap_frame, a.cap_a,
            a.cap_b, a.cap_r, a.pairs, a.lim_joint, a.lim_kind, a.lim_b, a.lim_n, a.lim_c, a.lim_lo, a.lim_hi,
            vel * p.vel_scale, acc * p.acc_scale, prior.mean, prior.prec, prior.const, w, p.prior_tau)


class BodyFitter:
    def __init__(self, model_path: str, params: Optional[BodyParams] = None, fusion=None):
        from ..smplx.ik import SmplxSkeleton
        self.p = params or BodyParams()
        self.fusion = fusion
        self.model = BodyModel(model_path)
        self.skeleton = SmplxSkeleton.from_npz(model_path)
        self.prior = Prior(self.p.prior)
        self.hands = HandPrior(self.p.hand_prior)
        self.state: Dict[int, _State] = {}
        self.stats = np.zeros(4)      # sums of the solver's info (iterations, QP iterations, active limits, collisions)
        self.calls = 0
        self.qp_calls_ipm = 0

    # ---- measurements -------------------------------------------------------------------------------------------
    def _information(self, X, C, centers):
        """Information matrices (V, K, 3, 3) of the views X (V, K, 3) with confidence C (V, K) (solver.information)."""
        f = self.fusion
        V, K = C.shape
        CEN = np.full((V, 3), np.nan)
        for v, c in enumerate(centers):
            if c is not None:
                CEN[v] = c
        A = np.empty((V, K, 3, 3))
        S.information(np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(C, dtype=np.float64), CEN,
                      f.lat, f.dep0, f.dep2, self.p.model_sigma, A)
        return A

    # ---- shape ------------------------------------------------------------------------------------------------
    def _shape(self, st: _State, fused26: np.ndarray) -> None:
        a, b = fused26[_LIMB_KP[:, 0]], fused26[_LIMB_KP[:, 1]]
        lens = np.linalg.norm(a - b, axis=1)
        for q, x in zip(st.bones, lens):
            if np.isfinite(x) and 0.1 < x < 0.7:
                q.append(float(x))
        st.n += 1
        if st.n % self.p.shape_every != 1:
            return
        target = {i: float(np.median(q)) for i, q in enumerate(st.bones) if len(q) >= 5}
        if not target:
            return
        st.betas = self.fit_betas(target, st.betas)
        st.arrays = self.model.arrays(st.betas)

    def fit_betas(self, target: Dict[int, float], betas, num: int = 10, reg: float = 1e-3, iters: int = 10):
        """First `num` betas whose limb lengths (SHAPE_LIMBS) match `target`. reg = 1e-3: a unit of beta changes a
        bone by ~2 cm, so a weight of 0.05 (the edge node's) keeps the average body (see ISTRUCTIONS)."""
        m = self.model
        betas = np.array(betas, dtype=np.float64)
        idx = sorted(target)
        tgt = np.array([target[i] for i in idx])
        for _ in range(iters):
            rest = m.rest_joints(betas)
            res, jac = [], []
            for k, i in enumerate(idx):
                ja, jb = SHAPE_LIMBS[i]
                d = rest[ja] - rest[jb]
                n = np.linalg.norm(d)
                res.append(n - tgt[k])
                jac.append((d / max(n, 1e-9)) @ (m.j_dirs[ja, :, :num] - m.j_dirs[jb, :, :num]))
            res, jac = np.array(res), np.array(jac)
            step = np.linalg.solve(jac.T @ jac + reg * np.eye(num), jac.T @ res + reg * betas[:num])
            betas[:num] -= step
            if np.abs(step).max() < 1e-4:
                break
        betas[:num] = np.clip(betas[:num], -3.0, 3.0)
        return betas

    # ---- initialization from the closed-form IK -------------------------------------------------------------------
    def _init_pose(self, st: _State, fused26: np.ndarray) -> bool:
        from ..smplx import ik_numba
        from ..smplx_fit import halpe26_many
        kp, valid = halpe26_many(fused26[None, :N_JOINTS], fused26[None, N_JOINTS:])
        from ..smplx.skeleton import KP
        if not (valid[0, KP['left_hip']] and valid[0, KP['right_hip']]):
            return False
        rest55 = self.skeleton.rest_joints(st.betas)[None]
        rotvec = np.zeros((1, 55, 3))
        pelvis = np.zeros((1, 3))
        ok = np.zeros(1, dtype=np.bool_)
        joints = np.zeros((1, 55, 3))
        ik_numba.solve_rotvec_many(np.ascontiguousarray(kp), np.ascontiguousarray(valid), np.ascontiguousarray(rest55),
                                   np.zeros((1, 55, 3)), np.zeros(1, dtype=np.bool_), rotvec, pelvis, ok, joints,
                                   False)
        if not ok[0]:
            return False
        a = st.arrays
        R = np.zeros((NJ, 3, 3))
        for j in range(NJ):
            R[j] = S.rot_exp(rotvec[0, j]) if a.kind[j] != 0 else np.eye(3)   # 0: FIXED
        # tied joints: the spine shares one rotation (the IK already does), neck and head half each
        for j in (6, 9):
            R[j] = R[3]
        half = S.rot_exp(0.5 * S.rot_log(R[NECK] @ R[HEAD]))
        R[NECK] = half
        R[HEAD] = half
        # AXES joints: the coordinates closest to the IK rotation, within their ranges
        theta = np.zeros((NJ, 3))
        for j in range(NJ):
            if a.kind[j] == AXES:
                theta[j] = axes_coordinates(R[j], a.axes[j], a.nax[j], a.hinge_lo[j], a.hinge_hi[j])
                R[j] = S.axes_rot(a.axes[j], a.nax[j], theta[j])
        st.R, st.theta, st.t = R, theta, pelvis[0].copy()
        return True

    # ---- one step -------------------------------------------------------------------------------------------------
    def fit(self, tid: int, T: float, X: np.ndarray, C: np.ndarray, centers: List[Optional[np.ndarray]],
            fused26: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, dict]]:
        """X (V, 26, 3) views of the person at time T (ms), C (V, 26) confidences, centers: camera centre per view
        (or None), fused26 (26, 3): their plain fusion (shape, start). Returns (keypoints (26, 3), views per
        keypoint (26,), body dict) or None (no hips yet)."""
        p = self.p
        st = self.state.get(tid)
        if st is None:
            st = self.state[tid] = _State(self.model, p.bone_history)
        self._shape(st, fused26)
        a = st.arrays
        valid = (C > 0) & np.all(np.isfinite(X), axis=2)
        Xc = np.where(valid[..., None], X, 0.0)
        A = self._information(Xc, np.where(valid, C, 0.0), centers)
        dt = None if st.t_ms is None else (T - st.t_ms) / 1000.0
        fresh = st.R is None or dt is None or dt * 1000.0 > p.reinit_ms or dt <= 0
        if fresh:
            if not self._init_pose(st, fused26):
                return None
            has_prev, has_prev2, n_iter = False, False, p.init_iters
            Rp, thp, tp = st.R.copy(), st.theta.copy(), st.t.copy()
            dt = 0.033 if dt is None or dt <= 0 else dt
        else:
            Rp, thp, tp = st.R.copy(), st.theta.copy(), st.t.copy()
            has_prev, has_prev2, n_iter = True, st.has_aprev, p.iters
            # constant-velocity prediction as the starting point
            if st.has_aprev and st.dt_prev > 0:
                ratio = min(dt / st.dt_prev, 2.0)
                S.apply_step(st.aprev * ratio, st.R, st.t, st.theta, a.kind, a.dof, a.nax, a.axes)
        K = len(KEYPOINTS)
        out_kp = np.zeros((K, 3))
        out_a = np.zeros(ND)
        out_w = np.zeros(valid.shape)
        info = np.zeros(4, dtype=np.int64)
        Hd = np.zeros((ND, ND))
        S.fit_person(*_args(a, p, self.prior), np.ascontiguousarray(Xc), np.ascontiguousarray(A),
                     np.ascontiguousarray(valid),
                     st.R, st.theta, st.t, Rp, thp, tp, st.aprev, has_prev, has_prev2, dt, st.dt_prev,
                     n_iter, p.trust_rot, p.trust_pos, p.cauchy, p.prior_rot, p.prior_pos, p.coll_scale,
                     p.coll_margin, p.collisions, out_kp, out_a, out_w, info, Hd)
        if not np.all(np.isfinite(st.R)) or not np.all(np.isfinite(st.t)):
            st.R = None   # restart next time
            return None
        self.stats += info
        self.calls += 1
        self.qp_calls_ipm += int(info[1] > 0)
        if has_prev:
            st.aprev = out_a
            st.dt_prev = dt
            st.has_aprev = True
        else:
            st.has_aprev = False
        st.t_ms = T
        n = (out_w > p.min_weight).sum(axis=0)
        if p.kalman:
            out_kp = self._kalman(st, Hd, None if fresh else dt)
        return out_kp, n, self.smplx(st)

    def _kalman(self, st: _State, Hd: np.ndarray, dt: Optional[float]) -> np.ndarray:
        """Filters the fitted pose (st.R, st.theta, st.t); returns the keypoints of the filtered pose, which also
        becomes the SMPL-X output. The fit itself keeps running on its own (unfiltered) chain."""
        p, a = self.p, st.arrays
        try:
            rvar = p.kf_r * np.diag(np.linalg.inv(Hd + p.kf_damp * np.eye(ND)))
        except np.linalg.LinAlgError:
            rvar = np.full(ND, 1.0 / p.kf_damp)
        if dt is None or st.kf is None:
            P = np.zeros((ND, 2, 2))
            P[:, 0, 0] = rvar
            P[:, 1, 1] = 4.0   # (2 rad/s)^2, or (m/s)^2: unknown velocity
            st.kf = [st.R.copy(), st.theta.copy(), st.t.copy(), np.zeros(ND), P]
        else:
            q = np.full(ND, p.kf_q_rot)
            q[3:6] = p.kf_q_pos
            Rf, thf, tf, vf, P = st.kf
            S.kalman_step(Rf, thf, tf, vf, P, st.R, st.theta, st.t, rvar, q, dt, a.kind, a.dof, a.nax, a.axes,
                          a.hinge_lo, a.hinge_hi)
        out = np.zeros((len(KEYPOINTS), 3))
        S.keypoints(st.kf[0], st.kf[2], a.rest, a.kp_frame, a.kp_off, out)
        return out

    def smplx(self, st: _State) -> dict:
        """SMPL-X parameters of the current pose (hands, jaw, expression at zero)."""
        kf = self.p.kalman and st.kf is not None
        R, th, t = (st.kf[0], st.kf[1], st.kf[2]) if kf else (st.R, st.theta, st.t)
        rotvec = np.zeros((55, 3))
        for j in range(NJ):
            rotvec[j] = S.rot_log(R[j])
        if self.hands.layers:
            a = st.arrays
            q = np.zeros(ND)
            S.pose_coordinates(R, th, a.kind, a.dof, a.nax, q, np.zeros((ND, ND)))
            if kf:
                v = st.kf[3]
            elif st.has_aprev and st.dt_prev > 0:
                v = st.aprev / st.dt_prev
            else:
                v = np.zeros(ND)
            rotvec[25:55] = self.hands(q[6:], v[6:]).reshape(30, 3)
        return {'rotvec': rotvec, 'pelvis': t.copy(), 'betas': st.betas.copy()}

    def forget(self, alive) -> None:
        for k in [k for k in self.state if k not in alive]:
            del self.state[k]


def warmup(model_path: str, prior: str = '', hand_prior: str = '') -> None:
    """Fits a synthetic person for a few steps, so that numba compiles (and caches) every solver function: run at
    image build time (Dockerfile.bevibe), the pod then starts without compiling."""
    from ..fusion import FusionParams
    p = BodyParams(prior=prior, hand_prior=hand_prior, kalman=True)
    fitter = BodyFitter(model_path, p, FusionParams())
    a = fitter.model.arrays(np.zeros(fitter.model.num_betas))
    kp = np.zeros((len(KEYPOINTS), 3))
    S.keypoints(np.broadcast_to(np.eye(3), (NJ, 3, 3)).copy(), np.array([0.0, 0.0, 3.0]), a.rest, a.kp_frame, a.kp_off,
                kp)
    centers = [np.array([0.0, 0.0, 0.0]), np.array([3.0, 0.0, 3.0])]
    rng = np.random.default_rng(0)
    for step in range(4):
        X = np.stack([kp + rng.normal(0, 0.01, kp.shape) for _ in centers])
        C = np.where(np.isfinite(X[..., 0]), 0.9, 0.0)
        X = np.nan_to_num(X)
        res = fitter.fit(0, 1000.0 + 66.0 * step, X, C, centers, np.nan_to_num(kp))
        if step and res is None:
            raise RuntimeError('warmup fit failed')


if __name__ == '__main__':
    import sys
    warmup(*sys.argv[1:])
    print('body fit compiled')
