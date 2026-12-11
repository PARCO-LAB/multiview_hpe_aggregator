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

from .joints import EXTRA, LEGACY_PARTS
from .smplx.ik import SHAPE_BONES, KeypointIK, SmplxSkeleton, fit_betas
from .smplx.skeleton import HALPE26, KP, ROTVEC53_FROM_SMPLX55

DECIMALS = 5


@dataclass
class SmplxParams:
    bone_history: int = 90     # updates of bone lengths kept per person for the shape fit
    shape_every: int = 15      # refit the shape every N updates
    min_bones: int = 5         # samples of a bone needed to use it in the shape fit
    joints: int = 55           # SMPL-X joints output per person (0 = none, 22 = body, 55 = all)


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


def _r(a):
    return np.round(np.asarray(a, dtype=np.float64), DECIMALS).tolist()


class SmplxFitter:
    def __init__(self, model_path: str, params: Optional[SmplxParams] = None, skeleton: Optional[SmplxSkeleton] = None):
        self.p = params or SmplxParams()
        self.skeleton = skeleton if skeleton is not None else SmplxSkeleton.from_npz(model_path)
        self.ik = KeypointIK(self.skeleton)
        self.state: Dict[int, dict] = {}

    def fit(self, track_id: int, xyz18: np.ndarray, ext: Optional[np.ndarray]) -> Optional[dict]:
        """SMPL-X person of a track (None when the hips are not known). Call once per output step per track."""
        st = self.state.get(track_id)
        if st is None:
            st = self.state[track_id] = dict(bones=[deque(maxlen=self.p.bone_history) for _ in SHAPE_BONES],
                                             betas=np.zeros(self.skeleton.num_betas), n=0, prev=None)
        kp, valid = halpe26(xyz18, ext)
        self._shape(st, kp, valid)
        sol = self.ik.solve(kp, valid, st['betas'], st['prev'])
        if sol is None:
            return None
        rotvec, pelvis = sol
        st['prev'] = rotvec
        rot = rotvec[ROTVEC53_FROM_SMPLX55]
        out = {
            'pelvis': _r(pelvis),
            'global_orient': _r(rot[0]),
            'body_pose': _r(rot[1:22].reshape(-1)),
            'left_hand_pose': _r(rot[22:37].reshape(-1)),
            'right_hand_pose': _r(rot[37:52].reshape(-1)),
            'jaw_pose': _r(rot[52]),
            'betas': _r(st['betas']),
            'expression': [0.0] * 10,
        }
        if self.p.joints > 0:
            rest0 = self.skeleton.rest_joints(st['betas'])[0]
            joints, _ = self.skeleton.forward(rotvec, st['betas'], pelvis - rest0)
            out['joints'] = _r(joints[:self.p.joints])
        return out

    def _shape(self, st, kp, valid):
        for i, ((a, b), _joints) in enumerate(SHAPE_BONES):
            if valid[KP[a]] and valid[KP[b]]:
                st['bones'][i].append(float(np.linalg.norm(kp[KP[a]] - kp[KP[b]])))
        st['n'] += 1
        if st['n'] % self.p.shape_every == 1:
            lengths = {i: float(np.median(q)) for i, q in enumerate(st['bones']) if len(q) >= self.p.min_bones}
            if lengths:
                st['betas'] = fit_betas(self.skeleton, lengths, prior=st['betas'])

    def forget(self, alive_ids) -> None:
        """Drops the state of tracks that no longer exist."""
        for k in [k for k in self.state if k not in alive_ids]:
            del self.state[k]
