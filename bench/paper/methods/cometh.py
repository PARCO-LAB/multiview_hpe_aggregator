"""COMETH on the common snapshots, with the aggregator of this repository (association, tracking, publication rules).

    .venv/bin/python bench/paper/methods/cometh.py <scene> [<scene> ...] --net <net> --kind 2d|3d [--method qpik|mapik|mean]
        [--cameras all|k1+k2] [--max-ticks N] [--set MAP_ROBUSTNESS=inf,...] [--label mapik-norobust] [--off prior,memory,...]

- qpik: the published engine. 3D: every camera is a target of the same weight. 2D: it has no notion of a ray, so the points
  triangulated between the cameras are its only target.
- mean: no body model, to tell the fusion from the association, which is the same for the three: the mean of the cameras (3D)
  or the triangulated point (2D). A joint that no camera (2D: only one) sees is missing.
- mapik: ours. 3D: cameras weighted by their uncertainty. 2D: the rays themselves.

--off removes parts of mapik, for the ablation:
  prior     no preferred pose: every angle is free within the limits of qpIK (sd 60 deg, no correlation, no AMASS range)
  corr      prior with the variances only, no covariance between joints
  memory    every tick starts from the prior: nothing kept but the scale of the bones and the offsets
  offsets   the keypoints of the network are those of the model
  robust    no discount for the targets far from the pose
  conf      (2D) the confidence that the pose network gives to each keypoint is ignored
  cov       (3D) same weight for every camera in every direction
  limits    no joint limits
  depth     (3D) the depth is ignored: only the direction of each point is used, as with colour cameras

Thresholds and every other parameter: the defaults of the repository, chosen on the dev scenes only.

--offline: writes also the version for recordings, with each pose corrected by those that came later (COMETH/smoother.py).

--single (label mapik3): the same, but it does not wait for a second camera: a person that only one camera sees is placed by the
feet on the floor and by the apparent length of the limbs, so one camera is enough.

This is the second version of mapik (label mapik2). The first one (label mapik: also a floor, a prior on the inclination of
the pelvis, a forgetting that depends on the speed, a lateral error that grows with the distance, a network that guesses the
keypoints nobody sees, learned joint limits) is in the commits 2de6964 of this repository and 204c6e9 of COMETH.
"""
import argparse
import contextlib
import io
import logging
import os
import sys
import time
import traceback
import warnings

for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(v, '1')
warnings.filterwarnings('ignore')
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [ROOT, os.path.dirname(HERE)]
import common as C  # noqa: E402
from util import GlobalOption as GO  # noqa: E402

PRIOR = os.path.expanduser('~/.cache/cometh/pose_prior.npz')
VERSION = {'mapik': 'mapik2'}       # label of the results
PARTS = ['nose', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist',
         'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']   # of the 18 of Joints
FROM_COCO, TO_12 = [C.COCO.index(p) for p in PARTS], [PARTS.index(j) for j in C.JOINTS]
OFF = ['prior', 'corr', 'memory', 'offsets', 'robust', 'conf', 'cov', 'limits', 'depth']


class Subscriber:
    """The interface that the aggregator expects of the communicators, on one snapshot at a time."""

    def __init__(self, scene, cams):
        self.camera_positions = {scene.cameras[c]: scene.centers[c] for c in cams}
        self.camera_calibrations = {scene.cameras[c]: (scene.E[c], scene.K[c]) for c in cams}
        self.now = {}

    def get_skeletons_interval_timestamp(self, *_):
        return self.now


def subscriber_time(scene, tick):
    return int(round(scene.t[tick])) + 1000                 # ms; 0 means "never" to the aggregator


def messages(scene, snapshot, tick, kind):
    out, t = {}, subscriber_time(scene, tick)
    for i, (c, people) in enumerate(snapshot.items()):
        m = {'timestamp': t, 'frame_id': tick}
        rows = []
        for p in people:
            k = [[] if np.isnan(x[0]) else [float(v) for v in x] for x in p[FROM_COCO]] + [[]] * 3
            rows.append(k)
        if kind == '2d':
            m['people2d'] = [{'score': 1., 'keypoints': k} for k in rows]
        else:
            m['continuousState'] = [[x if x else [np.nan] * 3 for x in k] for k in rows]
        out[(scene.cameras[c], i)] = [m]
    return out


def engine(kind, method, off, prior):
    """The aggregator class with the parts of the ablation removed."""
    import physics_aggregator as PA
    import ray_aggregator as RA
    from COMETH.COMETH import parameters as P
    GO.COMETH_PRIOR = prior if method == 'mapik' or kind == '2d' else ''
    if 'offsets' in off:
        P.MAP_OFFSET_SD, P.MAP_OFFSET_DRIFT, P.MAP_OFFSET_MAX = 1e-5, 1e-6, 1e-4
    if 'robust' in off:
        P.MAP_ROBUSTNESS = 1e6
    if 'conf' in off:
        P.MAP_CONFIDENCE_POWER = 0.
    if 'cov' in off:
        P.MAP_DEPTH_SD = (0., 0.)
    base = RA.RayAggregator if kind == '2d' else PA.DynamicAggregator

    class Engine(base):
        models = None           # those made since the start of the segment, only offline

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            p = self.prior
            if p is None or method != 'mapik':
                return
            if 'prior' in off:
                p.mean[6:], p.lower[:], p.upper[:] = 0, np.inf, -np.inf
                p.cov = np.diag(np.where(np.arange(len(p.mean)) < 6, 0, np.radians(60)**2))
            if 'corr' in off:
                p.cov = np.diag(np.diag(p.cov))
            p.sd = np.sqrt(np.diag(p.cov))

        def _new_dynamic_skeleton(self, name):
            s = super()._new_dynamic_skeleton(name)
            if self.models is not None:
                s.steps, s.poses = [], []
                self.models.append(s)
            if 'limits' in off:
                s.q_l, s.q_u = np.full_like(s.q_l, -np.pi), np.full_like(s.q_u, np.pi)
                s.q_l[3:6], s.q_u[3:6] = -np.inf, np.inf
            return s

        def fit_model(self, s, dt=100):
            self.fit_now(s, dt)
            if s.steps:                                     # not every tick has a step: all its points may be outliers
                s.poses.append((self.tick, s.pose.copy(), len(s.steps) - 1))

        def fit_now(self, s, dt):
            if 'memory' in off and s.pose is not None and s.covariance is not None:
                n = len(s.q_l)                              # as if the last pose was seen long ago; the offsets stay
                s.covariance[:n, :] = 0
                s.covariance[:, :n] = 0
                s.covariance[range(n), range(n)] = np.maximum(np.diag(self.prior.cov), 1e2 * (np.arange(n) < 6))
                q = s._nimble.getPositions()
                q[6:] = self.prior.mean[6:]
                s._nimble.setPositions(q)
            if method == 'mapik':
                if 'depth' in off:
                    return self.fit_directions(s, dt)
                return super().fit_model(s, dt)
            if kind == '3d' and method == 'qpik':
                return super().fit_model(s, dt)
            if kind == '3d':
                s.pose = np.nanmean(np.array(s.measurements)[:, self.mapping], axis=0)
                return
            points = self.triangulate(s.measurement_cameras, s.measurements)
            if np.isfinite(points).any():
                self.s12.load_from_numpy(points, s.kps)
                s.load_from_BODY12(self.s12)
                if method == 'qpik':
                    s.estimate_scale()
            if method == 'mean':
                s.pose = points
                s.keypoint_covariance, s.spread = np.zeros((len(self.mapping), 3, 3)), np.zeros((3, 3))
                return
            s.qpIK([s.first_points if s.pose is None else points], dt=dt, **self.floor)
            s.pose = s.to_numpy().reshape(-1, 3)
            s.keypoint_covariance, s.spread = np.zeros((len(self.mapping), 3, 3)), np.zeros((3, 3))

        def fit_directions(self, s, dt):
            """3D input, but after the first pose each point only counts for its direction. Scale: from the points, as usual."""
            if s.pose is None:
                return super().fit_model(s, dt)
            x = np.array(s.measurements)[:, self.mapping]
            self.s12.load_from_numpy(np.nanmean(x, 0), s.kps)
            s.load_from_BODY12(self.s12)
            s.estimate_scale()
            o = np.array([self.subscriber.camera_positions[c] for c in s.measurement_cameras])
            d = x - o[:, None]
            s.mapIK(list(d / np.linalg.norm(d, axis=-1, keepdims=True)), list(o), self.prior, dt=dt, rays=True)
            s.pose = s.to_numpy().reshape(-1, 3)
    return Engine


def smooth(ag, frames, prior):
    """Offline: replaces the poses in frames (one list per tick) with those corrected with the targets that came later."""
    from COMETH.COMETH.smoother import smooth as smooth_steps
    better = {}
    for s in ag.models:
        if s.steps:
            poses = smooth_steps(s, prior)
            for tick, pose, i in s.poses:
                better.setdefault(tick, []).append((pose, poses[i]))
    order, n = [ag.mapping.index(PARTS.index(j)) for j in C.JOINTS], 0
    for tick, new in better.items():
        for i, (who, x) in enumerate(frames[tick]):
            for pose, y in new:
                if np.nanmax(np.abs(pose[order] - x)) < 1e-3:
                    frames[tick][i], n = (who, y[order]), n + 1
                    break
    ag.models = []
    return n


def run(scene, ag, net, kind, cameras, max_ticks, offline=False):
    cams = scene.camera_subset(cameras)
    subscriber, snapshots = Subscriber(scene, cams), scene.snapshots(net, kind, cameras)
    ag.subscriber, ag.dynamic_skeletons, ag.last_step, ag.name = subscriber, [], None, -1
    frames, later, covariances, seconds, errors = [], [], [], 0., 0
    order = [ag.mapping.index(PARTS.index(j)) for j in C.JOINTS]
    ag.models = [] if offline else None
    for tick in range(min(len(scene), max_ticks or len(scene))):
        if tick and scene.segment[tick] != scene.segment[tick - 1]:
            ag.dynamic_skeletons, ag.last_step = [], None
            if offline:
                smooth(ag, later, ag.prior)
        ag.tick = tick
        subscriber.now = messages(scene, snapshots[tick], tick, kind)
        start = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                r = ag._getData()
        except Exception as e:                              # as the live loop does, the tick is lost
            errors, r = errors + 1, None
            if errors == 1:
                traceback.print_exc()
        seconds += time.perf_counter() - start
        frames.append([(p['body_id'], np.array(p['keypoints'])[TO_12]) for p in (r or {}).get('con', [])])
        later.append(list(frames[-1]))
        models = {s.name: s for s in ag.dynamic_skeletons}
        for i, _ in frames[-1]:                             # and for how long nobody has seen the person (s), cameras of each joint
            c, n = getattr(models[i], 'keypoint_covariance', None), getattr(models[i], 'keypoint_views', None)
            age = (subscriber_time(scene, tick) - models[i].timestamp) / 1000
            covariances.append((np.full((12, 3, 3), np.nan) if c is None else c[order], age, np.zeros(12) if n is None or age > 0 else n[order]))
    if offline:
        smooth(ag, later, ag.prior)
    return frames, later, covariances, seconds, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--net', required=True, help='one or more, n1,n2')
    ap.add_argument('--kind', required=True, choices=['2d', '3d'])
    ap.add_argument('--method', default='mapik', choices=['qpik', 'mapik', 'mean'])
    ap.add_argument('--cameras', default='all', help='all, k1+k2, or more sets: all,k1+k2')
    ap.add_argument('--missing', action='store_true', help='skip the results that exist')
    ap.add_argument('--max-ticks', type=int)
    ap.add_argument('--off', default='')
    ap.add_argument('--set', default='', help='parameters of COMETH (MAP_*) or GlobalOption (COMETH_*), only for experiments')
    ap.add_argument('--label')
    ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--covariance', action='store_true', help='write also the covariance of each joint (.cov.npz, same rows as the result)')
    ap.add_argument('--single', action='store_true', help='2D: also the people that one camera sees (COMETH_RAY_SINGLE); label mapik3')
    ap.add_argument('--offline', action='store_true', help='write also the offline version (label + -offline)')
    a = ap.parse_args()
    off = [x for x in a.off.split(',') if x]
    assert set(off) <= set(OFF), off
    from COMETH.COMETH import parameters as P
    for k, v in (x.split('=') for x in a.set.split(',') if x):
        where = P if hasattr(P, k) else GO
        assert hasattr(where, k), k
        setattr(where, k, tuple(map(float, v.split('+'))) if '+' in v else float(v))
    if a.single:
        assert a.kind == '2d' and a.method == 'mapik'
        GO.COMETH_RAY_SINGLE = True
    label = a.label or ('mapik3' if a.single else VERSION.get(a.method, a.method)) + ''.join('-' + x for x in off)
    # One for all the scenes: Nimble gives other names to the dofs of the models loaded after the first ones are gone
    ag = engine(a.kind, a.method, off, a.prior)(None, 67., 67., False, None, False, logging.CRITICAL, False)
    for name in a.scenes:
        scene = C.Scene(name)
        for net, cameras in [(n, c) for n in a.net.split(',') for c in a.cameras.split(',')]:
            if not os.path.exists(os.path.join(scene.root, '%s_%s.npz' % (net, a.kind))):
                continue
            path = C.result_path(name, label + '-offline' * a.offline, net, a.kind, cameras)
            if a.missing and os.path.exists(path[:-4] + '.cov.npz' if a.covariance else path):
                continue
            frames, later, covariances, seconds, errors = run(scene, ag, net, a.kind, cameras, a.max_ticks, a.offline)
            C.save_result(name, label, net, a.kind, cameras, frames, seconds)
            if a.covariance:
                np.savez_compressed(C.result_path(name, label, net, a.kind, cameras)[:-4] + '.cov.npz', age=np.array([x[1] for x in covariances], np.float32),
                                    views=np.array([x[2] for x in covariances], np.int8).reshape(-1, 12),
                                    cov=np.array([x[0] for x in covariances], np.float32).reshape(-1, 12, 3, 3))
            if a.offline:
                C.save_result(name, label + '-offline', net, a.kind, cameras, later, seconds)
            print('%s %s %s %s %s: %d ticks, %.1f ms/tick, %d errors' % (name, label, net, a.kind, cameras, len(frames),
                                                                         1000 * seconds / max(len(frames), 1), errors), flush=True)


if __name__ == '__main__':
    main()
