"""COMETH on the common snapshots, with the aggregator of this repository (association, tracking, publication rules).

    .venv/bin/python bench/paper/methods/cometh.py <scene> [<scene> ...] --net <net> --kind 2d|3d [--method qpik|mapik|mean]
        [--cameras all|k1+k2] [--max-ticks N] [--set MAP_ROBUSTNESS=inf,...] [--label mapik-norobust] [--off prior,memory,...]

- qpik: the published engine. 3D: every camera is a target of the same weight. 2D: it has no notion of a ray, so the points
  triangulated between the cameras are its only target.
- mean: no body model, to tell the fusion from the association, which is the same for the three: the mean of the cameras (3D)
  or the triangulated point (2D). A joint that no camera (2D: only one) sees is missing.
- mapik: ours. 3D: cameras weighted by their uncertainty. 2D: the rays themselves.

--off removes parts of mapik, for the ablation:
  prior     no preferred pose: every angle is free within the limits of qpIK (sd 60 deg, no correlation, no lean, no AMASS range)
  corr      prior with the variances only, no covariance between joints
  lean      no prior on the inclination of the pelvis
  network   no network that guesses the keypoints nobody sees from those seen and from where the others were
  memory    every tick starts from the prior: nothing kept but the scale of the bones and the offsets (so no network either)
  speed     the previous pose is forgotten at the same rate whatever the speed of the joint
  offsets   the keypoints of the network are those of the model
  robust    no discount for the targets far from the pose
  conf      (2D) the confidence that the pose network gives to each keypoint is ignored
  cov       same weight for every camera in every direction (3D) or at every distance (2D)
  limits    no joint limits
  floor     no floor
  depth     (3D) the depth is ignored: only the direction of each point is used, as with colour cameras

Floor, thresholds and every other parameter: the defaults of the repository, chosen on the dev scenes only.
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
NETWORK = os.path.expanduser('~/.cache/cometh/keypoint_net_all.npz')
PARTS = ['nose', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist',
         'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']   # of the 18 of Joints
FROM_COCO, TO_12 = [C.COCO.index(p) for p in PARTS], [PARTS.index(j) for j in C.JOINTS]
OFF = ['prior', 'corr', 'lean', 'network', 'memory', 'speed', 'offsets', 'robust', 'conf', 'cov', 'limits', 'floor', 'depth']


class Subscriber:
    """The interface that the aggregator expects of the communicators, on one snapshot at a time."""

    def __init__(self, scene, cams):
        self.camera_positions = {scene.cameras[c]: scene.centers[c] for c in cams}
        self.camera_calibrations = {scene.cameras[c]: (scene.E[c], scene.K[c]) for c in cams}
        self.now = {}

    def get_skeletons_interval_timestamp(self, *_):
        return self.now


def messages(scene, snapshot, tick, kind):
    out, t = {}, int(round(scene.t[tick])) + 1000           # 0 means "never" to the aggregator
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
    if 'floor' in off:
        GO.COMETH_FLOOR_MARGIN = np.inf
    if 'offsets' in off:
        P.MAP_OFFSET_SD, P.MAP_OFFSET_DRIFT, P.MAP_OFFSET_MAX = 1e-5, 1e-6, 1e-4
    if 'robust' in off:
        P.MAP_ROBUSTNESS = 1e6
    if 'conf' in off:
        P.MAP_CONFIDENCE_POWER = 0.
    if 'speed' in off:
        P.MAP_FORGETTING = (P.MAP_FORGETTING[0], 0.)
    if 'cov' in off:
        P.MAP_LATERAL_SD, P.MAP_DEPTH_SD = 0., (0., 0.)
    base = RA.RayAggregator if kind == '2d' else PA.DynamicAggregator

    class Engine(base):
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
            if 'prior' in off or 'lean' in off or 'corr' in off:
                p.lean_gain = np.zeros_like(p.lean_gain)
            if 'prior' in off or 'lean' in off:
                p.lean_cov = np.eye(2) * 1e6
            p.sd = np.sqrt(np.diag(p.cov))

        def _new_dynamic_skeleton(self, name):
            s = super()._new_dynamic_skeleton(name)
            if 'limits' in off:
                s.q_l, s.q_u = np.full_like(s.q_l, -np.pi), np.full_like(s.q_u, np.pi)
                s.q_l[3:6], s.q_u[3:6] = -np.inf, np.inf
            return s

        def fit_model(self, s, dt=100):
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
            s.mapIK(list(d / np.linalg.norm(d, axis=-1, keepdims=True)), list(o), self.prior, dt=dt, rays=True,
                    up=GO.ARROW_UP * np.eye(3)[GO.HEIGHT_AXIS], **self.floor, **self.map_options)
            s.pose = s.to_numpy().reshape(-1, 3)
    return Engine


def run(scene, ag, net, kind, cameras, max_ticks):
    cams = scene.camera_subset(cameras)
    subscriber, snapshots = Subscriber(scene, cams), scene.snapshots(net, kind, cameras)
    ag.subscriber, ag.dynamic_skeletons, ag.last_step, ag.name = subscriber, [], None, -1
    frames, seconds, errors = [], 0., 0
    for tick in range(min(len(scene), max_ticks or len(scene))):
        if tick and scene.segment[tick] != scene.segment[tick - 1]:
            ag.dynamic_skeletons, ag.last_step = [], None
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
    return frames, seconds, errors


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
    ap.add_argument('--network', default=NETWORK, help='network that guesses the keypoints nobody sees')
    ap.add_argument('--limits', default='', help='joint limits learned from motion capture')
    a = ap.parse_args()
    off = [x for x in a.off.split(',') if x]
    assert set(off) <= set(OFF), off
    from COMETH.COMETH import parameters as P
    for k, v in (x.split('=') for x in a.set.split(',') if x):
        where = P if hasattr(P, k) else GO
        assert hasattr(where, k), k
        setattr(where, k, tuple(map(float, v.split('+'))) if '+' in v else float(v))
    GO.COMETH_LIMITS = a.limits
    GO.COMETH_NETWORK = a.network if a.method == 'mapik' and not {'network', 'memory'} & set(off) else ''
    label = a.label or a.method + ''.join('-' + x for x in off)
    # One for all the scenes: Nimble gives other names to the dofs of the models loaded after the first ones are gone
    ag = engine(a.kind, a.method, off, a.prior)(None, 67., 67., False, None, False, logging.CRITICAL, False)
    for name in a.scenes:
        scene = C.Scene(name)
        for net, cameras in [(n, c) for n in a.net.split(',') for c in a.cameras.split(',')]:
            if not os.path.exists(os.path.join(scene.root, '%s_%s.npz' % (net, a.kind))):
                continue
            if a.missing and os.path.exists(C.result_path(name, label, net, a.kind, cameras)):
                continue
            frames, seconds, errors = run(scene, ag, net, a.kind, cameras, a.max_ticks)
            C.save_result(name, label, net, a.kind, cameras, frames, seconds)
            print('%s %s %s %s %s: %d ticks, %.1f ms/tick, %d errors' % (name, label, net, a.kind, cameras, len(frames),
                                                                         1000 * seconds / max(len(frames), 1), errors), flush=True)


if __name__ == '__main__':
    main()
