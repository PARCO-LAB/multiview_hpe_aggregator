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

from .body.fit import BodyParams
from .fusion import FusionParams, fuse_flat
from .inputs import Detection, Frame
from .joints import J as JI, LR_PAIRS, MIDPOINTS, N_EXTRA, N_JOINTS, TORSO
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
    reset_ms: float = 2000.0    # the clock went back by more than this (camera clocks reset or realigned): start over


@dataclass
class Params:
    assoc: AssocParams = field(default_factory=AssocParams)
    fusion: FusionParams = field(default_factory=FusionParams)
    track: TrackParams = field(default_factory=TrackParams)
    body: BodyParams = field(default_factory=BodyParams)


def dist_matrix(A: np.ndarray, B: np.ndarray, min_common: int, joints=None) -> np.ndarray:
    """Mean distance of the common joints between every skeleton of A (n, 18, 3) and B (m, 18, 3); inf if fewer
    than min_common joints in common."""
    if joints is not None:
        A, B = A[:, joints], B[:, joints]
    D = A[:, None] - B[None]
    d = np.sqrt((D * D).sum(axis=3))                           # (n, m, J), NaN where either is missing
    ok = np.isfinite(d)
    cnt = ok.sum(2)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(ok, d, 0.0).sum(2) / cnt
    return np.where(cnt >= min_common, mean, np.inf)


# joint order of a skeleton with left and right swapped
MIRROR = np.arange(N_JOINTS)
for _l, _r in LR_PAIRS:
    MIRROR[[_l, _r]] = _r, _l


def mirrored(xyz: np.ndarray) -> np.ndarray:
    return xyz[MIRROR]


class Aggregator:
    def __init__(self, params: Params, centers: Optional[Dict[str, Optional[np.ndarray]]] = None,
                 body_model: str = ''):
        """`body_model`: SMPLX_NEUTRAL.npz, needed by `fusion.method = body` (body/fit.py): the views of each person
        are fused by fitting the biomechanical skeleton; the plain fusion (`ray`) still gives the starting point."""
        self.p = params
        self.body = None
        self._fusion = params.fusion
        if params.fusion.method == 'body':
            if not body_model:
                raise ValueError('fusion.method = body needs the SMPL-X model (smplx-model)')
            from dataclasses import replace
            from .body.fit import BodyFitter
            self._fusion = replace(params.fusion, method='ray')
            self.body = BodyFitter(body_model, params.body, params.fusion)
        self.frames: Dict[str, Frame] = {}
        self.tracks: List[Track] = []
        self.centers = centers if centers is not None else {}
        self.last_step = -np.inf
        self.used: Dict[str, set] = {}
        Track.reset_ids()

    def add_frame(self, frame: Frame) -> None:
        reset = self.p.assoc.reset_ms
        old = self.frames.get(frame.cam)
        if old is None or frame.t >= old.t or old.t - frame.t > reset:
            self.frames[frame.cam] = frame
        if max(f.t for f in self.frames.values()) < self.last_step - reset:
            # every camera is now well behind the last step: the clocks went back (live: an edge node's clock was
            # reset, or clock.py realigned the cameras). Tracks and step time would wait for the old clock: drop them.
            self.frames = {c: f for c, f in self.frames.items() if f.t >= frame.t - reset}
            self.tracks = []
            self.used = {}
            self.last_step = -np.inf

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
        if self.tracks:
            pos0 = np.stack([tr.pos for tr in self.tracks])
            vel0 = np.stack([tr._vel() for tr in self.tracks])
            t0 = np.array([tr.t for tr in self.tracks])
        for f in frames:
            dets = f.detections
            if not dets:
                continue
            if self.tracks:
                preds = pos0 + vel0 * ((f.t - t0) / 1000.0)[:, None, None]   # Track.predict(f.t) of every track
                X = np.stack([d.xyz for d in dets])
                C = dist_matrix(X, preds, a.min_common, joints)
                flip = np.zeros(C.shape, dtype=bool)
                if a.fix_mirror:
                    Cm = dist_matrix(X[:, MIRROR], preds, a.min_common, joints)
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
        # fuse the views of the tracks and of the new people in one go
        updates = list(assigned.items())
        groups = [g for g in self._cluster(leftovers) if len({d.cam for d in g}) >= a.min_views_new]
        fused = self._fuse_many([(dets, self.tracks[k]) for k, dets in updates] + [(g, None) for g in groups], T)
        body_jobs = []   # (job index, track, is new)
        # update the tracks
        for i, ((k, dets), (z, n, ze)) in enumerate(zip(updates, fused)):
            tr = self.tracks[k]
            if self.body is not None:
                body_jobs.append((i, tr, False))
            else:
                tr.update(T, z, n)
                if ze is not None:
                    tr.update_extra(T, ze)
            tr.cams = {d.cam for d in dets}
        # new tracks
        for i, (group, (z, n, ze)) in enumerate(zip(groups, fused[len(updates):])):
            if np.isfinite(z[:, 0]).sum() >= a.min_common:
                tr = Track(T, z, n, self.p.track)
                tr.cams = {d.cam for d in group}
                if ze is not None:
                    tr.update_extra(T, ze)
                self.tracks.append(tr)
                if self.body is not None:
                    body_jobs.append((len(updates) + i, tr, True))
        if body_jobs:
            self._fit_bodies(T, body_jobs, fused)
        self._merge(T)
        self.tracks = [tr for tr in self.tracks if T - tr.t_update <= a.timeout_ms]
        if self.body is not None:
            self.body.forget({tr.id for tr in self.tracks})
        out = []
        for tr in self.tracks:
            if tr.hits >= a.min_hits and T - tr.t_update <= a.coast_ms:
                out.append((tr.id, tr.output(T), tr))
        return out, [f.frame_id for f in frames]

    def _fit_bodies(self, T: float, body_jobs, fused) -> None:
        """fusion.method = body: each person's views (moved to T, from _fuse_many) fitted by the skeleton."""
        FX, FC, CEN, task = self._views
        for i, tr, new in body_jobs:
            z, n, ze = fused[i]
            rows = np.flatnonzero(task == i)
            centers = [None if np.isnan(CEN[r, 0]) else CEN[r] for r in rows]
            f26 = np.concatenate([z, ze if ze is not None else np.full((N_EXTRA, 3), np.nan)])
            res = self.body.fit(tr.id, T, FX[rows], FC[rows], centers, f26)
            if res is None:
                if not new:   # no hips yet: plain fusion, as without the body
                    tr.update(T, z, n)
                    if ze is not None:
                        tr.update_extra(T, ze)
                continue
            kp, nv, body = res
            xyz = kp[:N_JOINTS].copy()
            for name, (l, r) in MIDPOINTS.items():
                xyz[JI[name]] = 0.5 * (xyz[JI[l]] + xyz[JI[r]])
                nv[JI[name]] = min(nv[JI[l]], nv[JI[r]])
            tr.update_body(T, xyz, nv[:N_JOINTS], kp[N_JOINTS:], new)
            tr.body = body

    def _fuse_many(self, jobs, T: float):
        """[(detections, track or None)] -> [(fused 18 joints, views per joint, fused joints.EXTRA keypoints or None)].
        Every fusion method works joint by joint, so the extra keypoints are fused with the joints and all the people
        in one call (fusion.fuse_flat); with `time_align` each view is moved to T with its track's velocity (the mean
        one for the extra keypoints)."""
        if not jobs:
            return []
        dets = [d for ds, _ in jobs for d in ds]
        full = [d.full() for d in dets]
        FX = np.stack([f[0] for f in full])
        FC = np.stack([f[1] for f in full])
        task = np.repeat(np.arange(len(jobs)), [len(ds) for ds, _ in jobs])
        slot = np.concatenate([np.arange(len(ds)) for ds, _ in jobs])
        CEN = np.full((len(dets), 3), np.nan)
        for k, d in enumerate(dets):
            c = self.centers.get(d.cam)
            if c is not None:
                CEN[k] = c
        if self.p.assoc.time_align:
            moving = np.array([tr is not None for _, tr in jobs])
            if moving.any():
                V = np.zeros((len(jobs), N_JOINTS + N_EXTRA, 3))
                for i, (_, tr) in enumerate(jobs):
                    if tr is not None:
                        v = tr._vel()
                        V[i, :N_JOINTS] = v
                        V[i, N_JOINTS:] = v.mean(0)
                dt = np.array([(T - d.t) / 1000.0 for d in dets])
                rows = np.flatnonzero(moving[task])
                FX[rows] = FX[rows] + V[task[rows]] * dt[rows, None, None]
        self._views = (FX, FC, CEN, task)
        M, N = fuse_flat(FX, FC, CEN, task, slot, len(jobs), self._fusion)
        has_ext = [any(d.ext_xyz is not None for d in ds) for ds, _ in jobs]
        return [(M[i, :N_JOINTS], N[i, :N_JOINTS], M[i, N_JOINTS:] if has_ext[i] else None) for i in range(len(jobs))]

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
        P = np.stack([tr.pos for tr in self.tracks]) + np.stack([tr._vel() for tr in self.tracks]) * (
            (T - np.array([tr.t for tr in self.tracks])) / 1000.0)[:, None, None]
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
