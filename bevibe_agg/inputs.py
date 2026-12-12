"""Decodes the edge node messages into per-camera frames of detections.

Per camera (base topic `<base>`, e.g. `befine/jetsonzed05`) the node publishes, with `suffix` = `/3d` in production:
- `<base><suffix>`: old format, `{"continuousState": [18 x [x,y,z] or []], "frame_id", "timestamp"}` (ms);
- `<base><suffix>/smplx`: format v1 frame message, people with `keypoints` (Halpe26, `[x,y,z,conf]` or null);
- `<base><suffix>/meta`: retained, keypoint names, extrinsics (camera -> world).

`source` picks the stream: `legacy` (old format only, confidence 1), `smplx` (frame messages only), `auto` (a camera's
old-format messages are used until its first smplx message, then only smplx: with format=both both streams carry the
same frame, and using both would count it twice).
"""
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .joints import EXTRA, EXTRA_LR, HALPE26, LR_PAIRS, N_EXTRA, N_JOINTS, fill_midpoints_many, keypoint_index


@dataclass
class Detection:
    cam: str
    t: float                 # ms, capture time
    xyz: np.ndarray          # (18, 3) world, metres, NaN = not measured
    conf: np.ndarray         # (18,) 0 = not measured
    local_id: Optional[int] = None
    ext_xyz: Optional[np.ndarray] = None   # (8, 3) joints.EXTRA keypoints (smplx stream only), NaN = not measured
    ext_conf: Optional[np.ndarray] = None  # (8,)
    _full: Optional[tuple] = field(default=None, repr=False, compare=False)

    def full(self):
        """(26, 3) and (26,): the 18 joints followed by the joints.EXTRA keypoints (NaN / 0 when not known), as the
        fusion takes them. Cached."""
        if self._full is None:
            if self.ext_xyz is None:
                ex, ec = np.full((N_EXTRA, 3), np.nan), np.zeros(N_EXTRA)
            else:
                ex, ec = self.ext_xyz, self.ext_conf
            self._full = (np.concatenate([self.xyz, ex]), np.concatenate([self.conf, ec]))
        return self._full

    def mirrored(self) -> 'Detection':
        """The same detection with left and right swapped (a person seen mirrored by the 2D detector)."""
        def swap(a, pairs):
            if a is None:
                return None
            m = a.copy()
            for l, r in pairs:
                m[[l, r]] = a[[r, l]]
            return m
        return Detection(self.cam, self.t, swap(self.xyz, LR_PAIRS), swap(self.conf, LR_PAIRS), self.local_id,
                         swap(self.ext_xyz, EXTRA_LR), swap(self.ext_conf, EXTRA_LR))


@dataclass
class Frame:
    cam: str
    t: float
    frame_id: int
    detections: List[Detection]


@dataclass
class Camera:
    name: str
    center: Optional[np.ndarray] = None      # (3,) world position, from the meta extrinsics
    kp_index: np.ndarray = field(default_factory=lambda: keypoint_index(HALPE26))
    ext_index: np.ndarray = field(default_factory=lambda: keypoint_index(HALPE26, EXTRA))
    seen_smplx: bool = False


class InputDecoder:
    def __init__(self, bases: List[str], suffix: str = '/3d', source: str = 'auto', min_conf: float = 0.0,
                 min_joints: int = 5):
        assert source in ('auto', 'legacy', 'smplx')
        self.source, self.min_conf, self.min_joints = source, min_conf, min_joints
        self.cams: Dict[str, Camera] = {}
        self.routes: Dict[str, tuple] = {}
        for base in bases:
            name = base.rstrip('/').split('/')[-1]
            self.cams[name] = Camera(name)
            root = base.rstrip('/') + suffix
            self.routes[root] = (name, 'legacy')
            self.routes[root + '/smplx'] = (name, 'smplx')
            self.routes[root + '/meta'] = (name, 'meta')

    def topics(self) -> List[str]:
        return [t for t, (_, kind) in self.routes.items() if kind == 'meta' or self.source in ('auto', kind)]

    def centers(self) -> Dict[str, Optional[np.ndarray]]:
        return {n: c.center for n, c in self.cams.items()}

    def feed(self, topic: str, msg) -> Optional[Frame]:
        route = self.routes.get(topic)
        if route is None:
            return None
        name, kind = route
        cam = self.cams[name]
        # messages that are dropped below are not even parsed
        if (kind == 'smplx' and self.source == 'legacy') or (
                kind == 'legacy' and (self.source == 'smplx' or (self.source == 'auto' and cam.seen_smplx))):
            return None
        if isinstance(msg, (bytes, bytearray, str)):
            msg = _loads_slim(msg) if kind == 'smplx' else json.loads(msg)
        if kind == 'meta':
            self._meta(cam, msg)
            return None
        if kind == 'smplx':
            if self.source == 'legacy':
                return None
            cam.seen_smplx = True
            return self._smplx(cam, msg)
        if self.source == 'smplx' or (self.source == 'auto' and cam.seen_smplx):
            return None
        return self._legacy(cam, msg)

    def _meta(self, cam: Camera, msg) -> None:
        if msg.get('keypoint_names'):
            cam.kp_index = keypoint_index(msg['keypoint_names'])
            cam.ext_index = keypoint_index(msg['keypoint_names'], EXTRA)
        E = msg.get('extrinsics')
        if E is not None and msg.get('frame', 'world') == 'world':
            cam.center = np.asarray(E, dtype=float)[:3, 3]

    def _keep(self, xyz: np.ndarray, conf: np.ndarray) -> np.ndarray:
        """In place on (P, 18, 3) / (P, 18): drops keypoints below min_conf (and recomputes the midpoints); returns the
        people with at least min_joints keypoints."""
        if self.min_conf > 0:
            low = conf < self.min_conf
            xyz[low], conf[low] = np.nan, 0.0
            fill_midpoints_many(xyz, conf)
        return np.flatnonzero((conf > 0).sum(axis=1) >= self.min_joints)

    def _legacy(self, cam: Camera, msg) -> Frame:
        t = float(msg['timestamp'])
        people = msg.get('continuousState') or []
        dets = []
        if people:
            xyz = _legacy_array(people)
            conf = np.all(np.isfinite(xyz), axis=2).astype(float)
            xyz[conf == 0] = np.nan
            keep = self._keep(xyz, conf)  # (changes xyz/conf with min-conf: before the copies below)
            fx = np.concatenate([xyz, np.full((len(xyz), N_EXTRA, 3), np.nan)], axis=1)
            fc = np.concatenate([conf, np.zeros((len(xyz), N_EXTRA))], axis=1)
            for i in keep:
                dets.append(Detection(cam.name, t, xyz[i], conf[i], _full=(fx[i], fc[i])))
        return Frame(cam.name, t, int(msg.get('frame_id', -1)), dets)

    def _smplx(self, cam: Camera, msg) -> Frame:
        t = float(msg['timestamp'])
        people = [p for p in msg.get('people') or [] if p.get('keypoints')]
        dets = []
        if people:
            arr = _keypoint_array([p['keypoints'] for p in people])
            xyz, conf = _pick(arr, cam.kp_index)
            fill_midpoints_many(xyz, conf)
            ext_xyz, ext_conf = _pick(arr, cam.ext_index)
            if self.min_conf > 0:
                low = ext_conf < self.min_conf
                ext_xyz[low], ext_conf[low] = np.nan, 0.0
            keep = self._keep(xyz, conf)  # (changes xyz/conf with min-conf: before the copies below)
            fx = np.concatenate([xyz, ext_xyz], axis=1)
            fc = np.concatenate([conf, ext_conf], axis=1)
            for i in keep:
                dets.append(Detection(cam.name, t, xyz[i], conf[i], people[i].get('id'), ext_xyz[i], ext_conf[i],
                                      _full=(fx[i], fc[i])))
        return Frame(cam.name, t, int(msg.get('frame_id', -1)), dets)


# Fields of the smplx stream the aggregator does not use (3/4 of the numbers: 55 joints, pose, shape per person).
# Their array values are cut from the raw JSON before parsing, which is where the decoder spends its time.
_UNUSED = re.compile(rb'"(?:joints|body_pose|left_hand_pose|right_hand_pose|global_orient|jaw_pose|betas|expression)"'
                     rb'\s*:\s*\[[-+0-9.,\[\]\seE]*\]')


def _loads_slim(raw):
    """json.loads of a smplx message without the unused fields (each becomes "_": 0; JSON allows repeated keys);
    the full parse if anything is unexpected."""
    b = raw.encode() if isinstance(raw, str) else bytes(raw)
    try:
        msg = json.loads(_UNUSED.sub(b'"_":0', b))
        if isinstance(msg, dict):
            return msg
    except ValueError:
        pass
    return json.loads(b)


_NAN3 = [np.nan] * 3
_NAN4 = [np.nan] * 4


def _legacy_array(people) -> np.ndarray:
    """(P, 18, 3) of a continuousState: [x, y, z] per joint, [] / null / anything else = NaN."""
    try:
        rows = [[p if (p is not None and len(p) == 3) else _NAN3 for p in person[:N_JOINTS]]
                + [_NAN3] * (N_JOINTS - len(person[:N_JOINTS])) for person in people]
        return np.array(rows, dtype=float)
    except (TypeError, ValueError):  # malformed entries: one by one
        out = np.full((len(people), N_JOINTS, 3), np.nan)
        for i, person in enumerate(people):
            for j, p in enumerate(person[:N_JOINTS]):
                try:
                    v = np.asarray(p, dtype=float)
                except (TypeError, ValueError):
                    continue
                if v.shape == (3,):
                    out[i, j] = v
        return out


def _keypoint_array(lists) -> np.ndarray:
    """(P, K, 4) of the people's keypoint lists ([x, y, z, conf] or null); NaN rows for null, a missing confidence is
    NaN (read as 1)."""
    try:
        arr = np.array([[k if k is not None else _NAN4 for k in kps] for kps in lists], dtype=float)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return arr
    except (TypeError, ValueError):
        pass
    K = max(len(kps) for kps in lists)
    out = np.full((len(lists), K, 4), np.nan)
    for i, kps in enumerate(lists):
        for j, k in enumerate(kps):
            if k is None:
                continue
            try:
                v = np.asarray(k, dtype=float)[:4]
            except (TypeError, ValueError):
                continue
            if v.ndim == 1 and len(v) >= 3:
                out[i, j, :len(v)] = v
    return out


def _pick(arr: np.ndarray, index: np.ndarray):
    """Keypoints `index` (-1 = none) of (P, K, 4) -> xyz (P, n, 3) NaN where not valid, conf (P, n) 0 there."""
    P, K = arr.shape[:2]
    ok = (index >= 0) & (index < K)
    rows = np.full((P, len(index), 4), np.nan)
    rows[:, ok] = arr[:, index[ok]]
    fin = np.all(np.isfinite(rows[..., :3]), axis=2)
    valid = fin & (np.abs(np.where(fin[..., None], rows[..., :3], 0.0)).max(axis=2) < 100)
    xyz = np.where(valid[..., None], rows[..., :3], np.nan)
    conf = np.where(valid, np.where(np.isnan(rows[..., 3]), 1.0, rows[..., 3]), 0.0)
    return xyz, conf
