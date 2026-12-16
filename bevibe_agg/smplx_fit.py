"""SMPL-X parameters of each tracked person, fitted on the fused keypoints.

Same model and solver as the edge node (smplx/ik.py, a copy of mqtt_maeve_cpp bevibe_edge/smplx_ik.py): a closed-form
IK sets the body rotations from the 3D keypoints, and the shape (first 10 betas) is fitted every `shape_every`
updates on the median bone lengths of the last `bone_history` updates. Input per track: the 18 output joints plus
the joints.EXTRA keypoints (eyes, toes, heels: they turn the head and the feet; without them, e.g. with the old-format
stream only, head and feet keep the rest pose). Everything is in the world frame, so `global_orient` and `pelvis` are
world-frame too.

Per person the result has the fields of the edge node's format v1 person (mqtt_maeve_cpp README): `pelvis`,
`global_orient`, `body_pose` (21 x 3), `left_hand_pose`/`right_hand_pose` (zeros), `jaw_pose`, `betas` (16),
`expression` (zeros), `joints` (55 SMPL-X joints by forward kinematics, metres).

Needs SMPLX_NEUTRAL.npz (licensed, research only: never commit it or put it in a public image).
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from .joints import EXTRA, LEGACY_PARTS
from .smplx.ik import SHAPE_BONES, KeypointIK, SmplxSkeleton, fit_betas
from .smplx import ik_numba
from .smplx.ik_batch import BatchKeypointIK
from .smplx.skeleton import HALPE26, KP, ROTVEC53_FROM_SMPLX55

DECIMALS = 5


@dataclass
class SmplxParams:
    bone_history: int = 90     # updates of bone lengths kept per person for the shape fit
    shape_every: int = 15      # refit the shape every N updates
    min_bones: int = 5         # samples of a bone needed to use it in the shape fit
    joints: int = 55           # SMPL-X joints output per person (0 = none, 22 = body, 55 = all)
    solver: str = 'auto'       # numba: the edge node's IK compiled (smplx/ik_numba.py, ~40 us per person);
                               # batch: vectorized numpy for all the people of a step (smplx/ik_batch.py, ~14 ms per
                               # step + ~0.5 ms per person); python: the edge node's per-person solver (~2.2 ms per
                               # person). auto = numba if installed, else the faster of batch/python for the step.


# Halpe26 index of each output joint and of each EXTRA keypoint (mid_shoulders/mid_hips are not Halpe keypoints).
_FROM_LEGACY = [(i, KP[n]) for i, n in enumerate(LEGACY_PARTS) if n in KP]
_FROM_EXTRA = [(i, KP[n]) for i, n in enumerate(EXTRA)]


def halpe26(xyz18: np.ndarray, ext: Optional[np.ndarray]):
    """(26, 3) keypoints and (26,) validity from the 18 output joints and the EXTRA keypoints."""
    kp = np.zeros((len(HALPE26), 3))
    valid = np.zeros(len(HALPE26), dtype=bool)
    for src, arr in ((_FROM_LEGACY, xyz18), (_FROM_EXTRA, ext)):
        if arr is None:
            continue
        for i, k in src:
            if np.all(np.isfinite(arr[i])):
                kp[k], valid[k] = arr[i], True
    return kp, valid


_LEG_SRC = np.array([i for i, _ in _FROM_LEGACY])
_LEG_DST = np.array([k for _, k in _FROM_LEGACY])
_EXT_SRC = np.array([i for i, _ in _FROM_EXTRA])
_EXT_DST = np.array([k for _, k in _FROM_EXTRA])
_BONE_A = np.array([KP[a] for (a, b), _ in SHAPE_BONES])
_BONE_B = np.array([KP[b] for (a, b), _ in SHAPE_BONES])


def halpe26_many(xyz18: np.ndarray, ext: np.ndarray):
    """halpe26 for N people: xyz18 (N, 18, 3), ext (N, 8, 3) (NaN = not known)."""
    n = len(xyz18)
    kp = np.zeros((n, len(HALPE26), 3))
    valid = np.zeros((n, len(HALPE26)), dtype=bool)
    for src, dst, arr in ((_LEG_SRC, _LEG_DST, xyz18), (_EXT_SRC, _EXT_DST, ext)):
        v = arr[:, src]
        fin = np.all(np.isfinite(v), axis=2)
        kp[:, dst] = np.where(fin[..., None], v, 0.0)
        valid[:, dst] = fin
    return kp, valid


def _r(a):
    return np.round(np.asarray(a, dtype=np.float64), DECIMALS).tolist()


class SmplxFitter:
    def __init__(self, model_path: str, params: Optional[SmplxParams] = None, skeleton: Optional[SmplxSkeleton] = None):
        self.p = params or SmplxParams()
        self.skeleton = skeleton if skeleton is not None else SmplxSkeleton.from_npz(model_path)
        self.ik = KeypointIK(self.skeleton)
        self.bik = BatchKeypointIK(self.skeleton)
        self.state: Dict[int, dict] = {}

    def warmup(self) -> None:
        """Compiles (or loads from numba's cache) the numba solver now rather than at the first live step."""
        if self.p.solver in ('auto', 'numba'):
            ik_numba.warmup()

    def _state(self, track_id):
        st = self.state.get(track_id)
        if st is None:
            st = self.state[track_id] = dict(bones=[deque(maxlen=self.p.bone_history) for _ in SHAPE_BONES],
                                             betas=np.zeros(self.skeleton.num_betas), n=0, prev=None)
        return st

    def fit_many(self, items) -> Dict[int, Optional[dict]]:
        """SMPL-X person of each (track_id, xyz18, ext) of one step (None where the hips are not known)."""
        if not items:
            return {}
        solver = self.p.solver
        if solver == 'auto':
            solver = 'numba' if ik_numba.available else ('batch' if len(items) >= 8 else 'python')
        if solver == 'python':
            return {tid: self.fit(tid, xyz, ext) for tid, xyz, ext in items}
        if solver not in ('numba', 'batch'):
            raise ValueError('unknown SMPL-X solver %r' % solver)
        n = len(items)
        ids = [tid for tid, _, _ in items]
        states = [self._state(tid) for tid in ids]
        xyz = np.stack([x for _, x, _ in items])
        ext = np.stack([e if e is not None else np.full((len(_EXT_SRC), 3), np.nan) for _, _, e in items])
        kp, valid = halpe26_many(xyz, ext)
        self._shape_many(states, kp, valid)
        betas = np.stack([st['betas'] for st in states])
        has_prev = np.array([st['prev'] is not None for st in states])
        prev = np.zeros((n, 55, 3))
        for i, st in enumerate(states):
            if st['prev'] is not None:
                prev[i] = st['prev']
        res = {tid: None for tid in ids}
        go = valid[:, KP['left_hip']] & valid[:, KP['right_hip']]  # the per-person solver needs the hips
        if not go.any():
            return res
        idx = np.flatnonzero(go)
        if solver == 'numba':
            rotvec, pelvis, ok, joints = self._solve_numba(kp[idx], valid[idx], betas[idx], prev[idx], has_prev[idx])
            idx, rotvec, pelvis = idx[ok], rotvec[ok], pelvis[ok]
            joints = None if joints is None else joints[ok]
        else:
            rotvec, pelvis, ok = self.bik.solve(kp[idx], valid[idx], betas[idx], prev[idx], has_prev[idx])
            idx, rotvec, pelvis = idx[ok], rotvec[ok], pelvis[ok]
            joints = None
            if self.p.joints > 0 and len(idx):
                rest0 = self.bik.rest_joints(betas[idx])[:, 0]
                joints = self.bik.forward(rotvec, betas[idx], pelvis - rest0)
        for k, i in enumerate(idx):
            states[i]['prev'] = rotvec[k]
        for i, person in zip(idx, self._people(rotvec, pelvis, betas[idx], joints)):
            res[ids[i]] = person
        return res

    def from_poses(self, bodies) -> Dict[int, dict]:
        """SMPL-X persons of poses already solved by the skeleton fit (body/fit.py): [(track_id, {'rotvec' (55,3),
        'pelvis' (3,), 'betas'})]."""
        ids = [tid for tid, _ in bodies]
        rotvec = np.stack([b['rotvec'] for _, b in bodies])
        pelvis = np.stack([b['pelvis'] for _, b in bodies])
        betas = np.stack([b['betas'] for _, b in bodies])
        joints = None
        if self.p.joints > 0:
            rest0 = self.bik.rest_joints(betas)[:, 0]
            joints = self.bik.forward(rotvec, betas, pelvis - rest0)
        return dict(zip(ids, self._people(rotvec, pelvis, betas, joints)))

    def _solve_numba(self, kp, valid, betas, prev, has_prev):
        n = len(kp)
        rest = np.ascontiguousarray(self.bik.rest_joints(betas))
        rotvec = np.zeros((n, 55, 3))
        pelvis = np.zeros((n, 3))
        ok = np.zeros(n, dtype=np.bool_)
        do_joints = self.p.joints > 0
        joints = np.zeros((n, 55, 3))
        ik_numba.solve_rotvec_many(np.ascontiguousarray(kp, dtype=np.float64), np.ascontiguousarray(valid, dtype=np.bool_),
                                   rest, np.ascontiguousarray(prev, dtype=np.float64),
                                   np.ascontiguousarray(has_prev, dtype=np.bool_), rotvec, pelvis, ok, joints, do_joints)
        return rotvec, pelvis, ok, joints if do_joints else None

    def fit(self, track_id: int, xyz18: np.ndarray, ext: Optional[np.ndarray]) -> Optional[dict]:
        """SMPL-X person of one track with the per-person solver (the reference for fit_many)."""
        st = self._state(track_id)
        kp, valid = halpe26(xyz18, ext)
        self._shape(st, kp, valid)
        sol = self.ik.solve(kp, valid, st['betas'], st['prev'])
        if sol is None:
            return None
        rotvec, pelvis = sol
        st['prev'] = rotvec
        joints = None
        if self.p.joints > 0:
            rest0 = self.skeleton.rest_joints(st['betas'])[0]
            joints, _ = self.skeleton.forward(rotvec, st['betas'], pelvis - rest0)
        return self._person(rotvec, pelvis, st['betas'], joints)

    def _person(self, rotvec, pelvis, betas, joints) -> dict:
        return self._people(rotvec[None], pelvis[None], np.asarray(betas)[None],
                            None if joints is None else np.asarray(joints)[None])[0]

    def _people(self, rotvec, pelvis, betas, joints):
        """Output dicts of N people (rounded like the edge node's messages), built from whole arrays."""
        n = len(rotvec)
        if n == 0:
            return []
        rot = np.round(rotvec[:, ROTVEC53_FROM_SMPLX55], DECIMALS)
        go = rot[:, 0].tolist()
        body = rot[:, 1:22].reshape(n, -1).tolist()
        lh = rot[:, 22:37].reshape(n, -1).tolist()
        rh = rot[:, 37:52].reshape(n, -1).tolist()
        jaw = rot[:, 52].tolist()
        pel = np.round(pelvis, DECIMALS).tolist()
        bet = np.round(betas, DECIMALS).tolist()
        jts = None if joints is None else np.round(joints[:, :self.p.joints], DECIMALS).tolist()
        out = []
        for i in range(n):
            d = {'pelvis': pel[i], 'global_orient': go[i], 'body_pose': body[i], 'left_hand_pose': lh[i],
                 'right_hand_pose': rh[i], 'jaw_pose': jaw[i], 'betas': bet[i], 'expression': [0.0] * 10}
            if jts is not None:
                d['joints'] = jts[i]
            out.append(d)
        return out

    def _shape_many(self, states, kp, valid):
        """_shape of N people: bone lengths computed at once."""
        lengths = np.linalg.norm(kp[:, _BONE_A] - kp[:, _BONE_B], axis=2).tolist()
        ok = (valid[:, _BONE_A] & valid[:, _BONE_B]).tolist()
        for st, ln, v in zip(states, lengths, ok):
            for q, x, good in zip(st['bones'], ln, v):
                if good:
                    q.append(x)
            self._refit(st)

    def _shape(self, st, kp, valid):
        for i, ((a, b), _joints) in enumerate(SHAPE_BONES):
            if valid[KP[a]] and valid[KP[b]]:
                st['bones'][i].append(float(np.linalg.norm(kp[KP[a]] - kp[KP[b]])))
        self._refit(st)

    def _refit(self, st):
        st['n'] += 1
        if st['n'] % self.p.shape_every == 1:
            lengths = {i: float(np.median(q)) for i, q in enumerate(st['bones']) if len(q) >= self.p.min_bones}
            if lengths:
                st['betas'] = fit_betas(self.skeleton, lengths, prior=st['betas'])

    def forget(self, alive_ids) -> None:
        """Drops the state of tracks that no longer exist."""
        for k in [k for k in self.state if k not in alive_ids]:
            del self.state[k]
