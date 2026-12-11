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
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .joints import EXTRA, EXTRA_LR, HALPE26, LR_PAIRS, N_EXTRA, N_JOINTS, fill_midpoints, keypoint_index


@dataclass
class Detection:
    cam: str
    t: float                 # ms, capture time
    xyz: np.ndarray          # (18, 3) world, metres, NaN = not measured
    conf: np.ndarray         # (18,) 0 = not measured
    local_id: Optional[int] = None
    ext_xyz: Optional[np.ndarray] = None   # (8, 3) joints.EXTRA keypoints (smplx stream only), NaN = not measured
    ext_conf: Optional[np.ndarray] = None  # (8,)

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

    def feed(self, topic: str, msg) -> Optional[Frame]:
        route = self.routes.get(topic)
        if route is None:
            return None
        if isinstance(msg, (bytes, bytearray, str)):
            msg = json.loads(msg)
        name, kind = route
        cam = self.cams[name]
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

    def _keep(self, d: Detection) -> bool:
        if self.min_conf > 0:
            low = d.conf < self.min_conf
            d.xyz[low], d.conf[low] = np.nan, 0.0
            fill_midpoints(d.xyz, d.conf)
        return int((d.conf > 0).sum()) >= self.min_joints

    def _legacy(self, cam: Camera, msg) -> Frame:
        t = float(msg['timestamp'])
        dets = []
        for person in msg.get('continuousState') or []:
            xyz = np.full((N_JOINTS, 3), np.nan)
            conf = np.zeros(N_JOINTS)
            for i, p in enumerate(person[:N_JOINTS]):
                if p is not None and len(p) == 3 and all(v is not None for v in p) and np.all(np.isfinite(p)):
                    xyz[i], conf[i] = p, 1.0
            d = Detection(cam.name, t, xyz, conf)
            if self._keep(d):
                dets.append(d)
        return Frame(cam.name, t, int(msg.get('frame_id', -1)), dets)

    def _smplx(self, cam: Camera, msg) -> Frame:
        t = float(msg['timestamp'])
        dets = []
        for person in msg.get('people') or []:
            kps = person.get('keypoints')
            if not kps:
                continue
            arr = self._array(kps)
            xyz, conf = self._pick(arr, cam.kp_index, N_JOINTS)
            fill_midpoints(xyz, conf)
            ext_xyz, ext_conf = self._pick(arr, cam.ext_index, N_EXTRA)
            if self.min_conf > 0:
                low = ext_conf < self.min_conf
                ext_xyz[low], ext_conf[low] = np.nan, 0.0
            d = Detection(cam.name, t, xyz, conf, person.get('id'), ext_xyz, ext_conf)
            if self._keep(d):
                dets.append(d)
        return Frame(cam.name, t, int(msg.get('frame_id', -1)), dets)

    @staticmethod
    def _pick(kps, index, n):
        """Keypoints `index` (-1 = none) of a person's keypoint list ([x, y, z, conf] or null) -> xyz (n, 3), conf."""
        if not isinstance(kps, np.ndarray):
            kps = InputDecoder._array(kps)
        ok = (index >= 0) & (index < len(kps))
        rows = np.full((n, 4), np.nan)
        rows[ok] = kps[index[ok]]
        valid = np.all(np.isfinite(rows[:, :3]), axis=1) & (np.abs(np.nan_to_num(rows[:, :3])).max(axis=1) < 100)
        xyz = np.where(valid[:, None], rows[:, :3], np.nan)
        conf = np.where(valid, np.where(np.isnan(rows[:, 3]), 1.0, rows[:, 3]), 0.0)
        return xyz, conf

    @staticmethod
    def _array(kps) -> np.ndarray:
        """(K, 4) array of a keypoint list, NaN rows for null; a missing confidence is NaN (read as 1)."""
        out = np.full((len(kps), 4), np.nan)
        for i, k in enumerate(kps):
            if k is not None:
                try:
                    v = np.asarray(k, dtype=float)[:4]
                except (TypeError, ValueError):
                    continue
                if v.ndim == 1 and len(v) >= 3:
                    out[i, :len(v)] = v
        return out
