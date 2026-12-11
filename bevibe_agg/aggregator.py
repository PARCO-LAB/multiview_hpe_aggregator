"""The aggregator: per-camera frames in, fused and tracked people out.

`add_frame()` stores the latest frame of each camera. `step(T)` (called at most every `period_ms` of data time, on the
arrival of a frame) does:
1. takes the latest frame of each camera captured within `max_age_ms` of T;
2. associates each camera's detections to the existing tracks (Hungarian, cost = mean distance of the common joints
   to the track predicted at the frame time, gated at `gate`);
3. groups the detections left over across cameras (one per camera, mean distance <= `cluster_dist`) and opens a
   tentative track for each group seen by at least `min_views_new` cameras;
4. fuses the views of each track (fusion.py), optionally moving each view to T with the track velocity
   (`time_align`), and updates its filter (tracker.py);
5. merges tracks that describe the same person and drops tracks not updated for `timeout_ms`;
6. outputs the tracks confirmed (`min_hits` updates) and updated within `coast_ms`, as (id, (18, 3), Track).
Everything runs on data time (message timestamps), so live and offline runs behave the same.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .fusion import FusionParams, fuse, views
from .inputs import Detection, Frame
from .joints import LR_PAIRS, N_EXTRA, N_JOINTS, TORSO
from .tracker import Track, TrackParams


@dataclass
class AssocParams:
    period_ms: float = 33.0
    max_age_ms: float = 80.0
    gate: float = 0.5           # m, mean joint distance detection <-> track
    cluster_dist: float = 0.4   # m, mean joint distance between detections of a new person
    min_views_new: int = 2
    min_common: int = 3         # joints needed to compare two skeletons
    torso_only: bool = False    # association cost on the torso joints only
    min_hits: int = 3
    timeout_ms: float = 500.0
    coast_ms: float = 100.0
    merge_dist: float = 0.25    # m, two tracks closer than this are the same person
    time_align: bool = True
    fix_mirror: bool = True     # swap left/right of a view if that matches the track much better
    consume: bool = False       # use each camera frame in one step only


@dataclass
class Params:
    assoc: AssocParams = field(default_factory=AssocParams)
    fusion: FusionParams = field(default_factory=FusionParams)
    track: TrackParams = field(default_factory=TrackParams)


def dist_matrix(A: np.ndarray, B: np.ndarray, min_common: int, joints=None) -> np.ndarray:
    """Mean distance of the common joints between every skeleton of A (n, 18, 3) and B (m, 18, 3); inf if fewer
    than min_common joints in common."""
    if joints is not None:
        A, B = A[:, joints], B[:, joints]
    d = np.linalg.norm(A[:, None] - B[None], axis=3)          # (n, m, J), NaN where either is missing
    ok = np.isfinite(d)
    cnt = ok.sum(2)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(ok, d, 0.0).sum(2) / cnt
    return np.where(cnt >= min_common, mean, np.inf)


def mirrored(xyz: np.ndarray) -> np.ndarray:
    m = xyz.copy()
    for l, r in LR_PAIRS:
        m[[l, r]] = xyz[[r, l]]
    return m


class Aggregator:
    def __init__(self, params: Params, centers: Optional[Dict[str, Optional[np.ndarray]]] = None):
        self.p = params
        self.frames: Dict[str, Frame] = {}
        self.tracks: List[Track] = []
        self.centers = centers if centers is not None else {}
        self.last_step = -np.inf
        self.used: Dict[str, set] = {}
        Track.reset_ids()

    def add_frame(self, frame: Frame) -> None:
        old = self.frames.get(frame.cam)
        if old is None or frame.t >= old.t:
            self.frames[frame.cam] = frame

    def due(self, t: float) -> bool:
        return t >= self.last_step + self.p.assoc.period_ms

    def step(self, T: float):
        a = self.p.assoc
        self.last_step = T
        frames = [f for f in self.frames.values() if 0 <= T - f.t <= a.max_age_ms
                  and not (a.consume and f.frame_id in self.used.get(f.cam, ()))]
        for f in frames:
            self.used[f.cam] = {f.frame_id}
        assigned: Dict[int, List[Detection]] = {}
        leftovers: List[Detection] = []
        joints = TORSO if a.torso_only else None
        for f in frames:
            dets = f.detections
            if not dets:
                continue
            if self.tracks:
                preds = np.stack([tr.predict(f.t) for tr in self.tracks])
                X = np.stack([d.xyz for d in dets])
                C = dist_matrix(X, preds, a.min_common, joints)
                flip = np.zeros(C.shape, dtype=bool)
                if a.fix_mirror:
                    Cm = dist_matrix(np.stack([mirrored(x) for x in X]), preds, a.min_common, joints)
                    flip = Cm < 0.5 * C
                    C = np.where(flip, Cm, C)
                C = np.where(C <= a.gate, C, 1e6)
                rows, cols = linear_sum_assignment(C)
                used = set()
                for i, k in zip(rows, cols):
                    if C[i, k] >= 1e6:
                        continue
                    d = dets[i].mirrored() if flip[i, k] else dets[i]
                    assigned.setdefault(k, []).append(d)
                    used.add(i)
                leftovers += [d for i, d in enumerate(dets) if i not in used]
            else:
                leftovers += dets
        # update the tracks
        for k, dets in assigned.items():
            tr = self.tracks[k]
            z, n, ze = self._fuse(dets, tr, T)
            tr.update(T, z, n)
            if ze is not None:
                tr.update_extra(T, ze)
            tr.cams = {d.cam for d in dets}
        # new tracks
        for group in self._cluster(leftovers):
            if len({d.cam for d in group}) >= a.min_views_new:
                z, n, ze = self._fuse(group, None, T)
                if np.isfinite(z[:, 0]).sum() >= a.min_common:
                    tr = Track(T, z, n, self.p.track)
                    tr.cams = {d.cam for d in group}
                    if ze is not None:
                        tr.update_extra(T, ze)
                    self.tracks.append(tr)
        self._merge(T)
        self.tracks = [tr for tr in self.tracks if T - tr.t_update <= a.timeout_ms]
        out = []
        for tr in self.tracks:
            if tr.hits >= a.min_hits and T - tr.t_update <= a.coast_ms:
                out.append((tr.id, tr.output(T), tr))
        return out, [f.frame_id for f in frames]

    def _fuse(self, dets: List[Detection], tr: Optional[Track], T: float):
        """Fused 18 joints, views per joint, and fused joints.EXTRA keypoints (None if no view has them). Every
        fusion method works joint by joint, so the extra keypoints are fused in the same call; with `time_align`
        each view is moved to T with the track velocity (the mean one for the extra keypoints)."""
        xyz, conf, centers = views(dets, self.centers)
        has_ext = any(d.ext_xyz is not None for d in dets)
        if has_ext:
            ext = np.stack([d.ext_xyz if d.ext_xyz is not None else np.full((N_EXTRA, 3), np.nan) for d in dets])
            ext_c = np.stack([d.ext_conf if d.ext_conf is not None else np.zeros(N_EXTRA) for d in dets])
            xyz, conf = np.concatenate([xyz, ext], axis=1), np.concatenate([conf, ext_c], axis=1)
        if self.p.assoc.time_align and tr is not None:
            v = tr._vel()
            if has_ext:
                v = np.concatenate([v, np.broadcast_to(v.mean(0), (N_EXTRA, 3))])
            dt = np.array([(T - d.t) / 1000.0 for d in dets])
            xyz = xyz + v[None] * dt[:, None, None]
        z, n = fuse(xyz, conf, centers, self.p.fusion)
        if has_ext:
            return z[:N_JOINTS], n[:N_JOINTS], z[N_JOINTS:]
        return z, n, None

    def _cluster(self, dets: List[Detection]) -> List[List[Detection]]:
        """Greedy grouping across cameras: closest pairs first, one detection per camera per group."""
        a = self.p.assoc
        joints = TORSO if a.torso_only else None
        n = len(dets)
        if n == 0:
            return []
        D = dist_matrix(np.stack([d.xyz for d in dets]), np.stack([d.xyz for d in dets]), a.min_common, joints)
        cams = np.array([d.cam for d in dets])
        D[cams[:, None] == cams[None, :]] = np.inf
        groups = [[i] for i in range(n)]
        gid = list(range(n))
        pairs = sorted((D[i, j], i, j) for i in range(n) for j in range(i + 1, n) if D[i, j] <= a.cluster_dist)
        for c, i, j in pairs:
            gi, gj = gid[i], gid[j]
            if gi == gj:
                continue
            if {dets[x].cam for x in groups[gi]} & {dets[y].cam for y in groups[gj]}:
                continue
            # every member of the merged group must stay close to the others
            if any(D[x, y] > a.cluster_dist for x in groups[gi] for y in groups[gj]):
                continue
            groups[gi] += groups[gj]
            for y in groups[gj]:
                gid[y] = gi
            groups[gj] = []
        return [[dets[i] for i in g] for g in groups if g]

    def _merge(self, T: float) -> None:
        a = self.p.assoc
        if len(self.tracks) < 2:
            return
        P = np.stack([tr.predict(T) for tr in self.tracks])
        D = dist_matrix(P, P, a.min_common)
        drop = set()
        order = sorted(range(len(self.tracks)), key=lambda k: (self.tracks[k].t_first, self.tracks[k].id))
        for x in range(len(order)):
            i = order[x]
            if i in drop:
                continue
            for y in range(x + 1, len(order)):
                j = order[y]
                if j in drop:
                    continue
                if D[i, j] <= a.merge_dist:
                    # keep the older one (stable id), unless it is a tentative one and the other is confirmed
                    if self.tracks[i].hits < a.min_hits <= self.tracks[j].hits:
                        drop.add(i)
                        break
                    drop.add(j)
        self.tracks = [tr for k, tr in enumerate(self.tracks) if k not in drop]


def to_message(T: float, people, frame_ids, smplx: Optional[Dict[int, dict]] = None) -> dict:
    """The aggregator's Kafka/MQTT output (same format as the 2023 aggregator and COMETH). With `smplx` (body_id ->
    SMPL-X person, see smplx_fit.py) each person also gets a `smplx` field: consumers that read only `keypoints` and
    `body_id` (befine-viewer) are not affected."""
    con = []
    for pid, xyz, *_ in people:
        person = {'keypoints': [[float(v) for v in p] for p in xyz], 'body_id': int(pid)}
        if smplx is not None and smplx.get(pid) is not None:
            person['smplx'] = smplx[pid]
        con.append(person)
    return {'timestamp': int(round(T)), 'con': con, 'frame_ids': frame_ids}
