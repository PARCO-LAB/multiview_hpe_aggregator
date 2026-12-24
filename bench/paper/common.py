"""Common ground of the paper comparison: every method reads the same snapshots and is scored in the same way.

Only numpy and scipy, Python >= 3.8, so that it can be imported from the environment of any method.

A scene is a folder data/<scene>/ (git-ignored):

- scene.json: {"dataset", "cameras": [names], "K": [C x 3 x 3], "E": [C x 4 x 4, camera -> world], "size": [C x (w, h)],
  "t": [T, ms], "segment": [T], "segment_names": [...]}. World in metres, z up. A new segment is a new recording (other
  people or other action): methods with a memory start again.
- gt.npz: pose (T x P x 12 x 3, NaN = not annotated), order JOINTS. A person keeps the index P for a whole segment.
- <net>_2d.npz, <net>_3d.npz: the detections of every camera on its own, one row each: tick (row of t), cam, score,
  kp (M x 17 x 3). 2D: u, v (pixels, lens distortion ALREADY removed: use K alone), confidence; not seen = NaN, NaN, 0
  (the file has every point with its confidence, snapshots() applies the threshold SEEN unless raw=True).
  3D: position in the world (m), NaN = not seen. Order COCO.

A result is results/<scene>/<method>__<net>__<2d|3d>__<cameras>.npz: pose (N x 12 x 3, m, NaN = not estimated), tick (N),
id (N, identity over time; -1 for all if the method does not track), seconds (time spent in the method, no loading).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('PAPER_DATA', os.path.join(HERE, 'data'))
RESULTS = os.environ.get('PAPER_RESULTS', os.path.join(HERE, 'results'))
COCO = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow',
        'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle',
        'right_ankle']
JOINTS = COCO[5:]                       # the 12 joints that every method gives and every ground truth has
NETS = ['yolo26n', 'yolo26x', 'vitpose', 'multihmr']
SEEN = {'vitpose': 0.3}                 # a 2D point under this confidence (others 0.5, as on the edge node) is not seen


class Scene:
    def __init__(self, name):
        self.name, self.root = name, os.path.join(DATA, name)
        d = json.load(open(os.path.join(self.root, 'scene.json')))
        self.dataset, self.cameras = d['dataset'], d['cameras']
        self.K, self.E, self.size = (np.array(d[k], float) for k in ('K', 'E', 'size'))
        self.t, self.segment, self.segment_names = np.array(d['t'], float), np.array(d['segment']), d['segment_names']

    def __len__(self):
        return len(self.t)

    @property
    def centers(self):
        return self.E[:, :3, 3]

    @property
    def P(self):
        """C x 3 x 4 projection matrices, world (m) -> pixels."""
        R = self.E[:, :3, :3].transpose(0, 2, 1)
        return self.K @ np.concatenate([R, -R @ self.E[:, :3, 3:]], axis=2)

    def camera_subset(self, cameras):
        """'all', a list of names, or a string 'k1+k2' -> indices"""
        if cameras in (None, 'all'):
            return list(range(len(self.cameras)))
        return [self.cameras.index(c) for c in (cameras.split('+') if isinstance(cameras, str) else cameras)]

    def nets(self, kind):
        return [f[:-len('_%s.npz' % kind)] for f in sorted(os.listdir(self.root)) if f.endswith('_%s.npz' % kind)]

    def snapshots(self, net, kind='2d', cameras='all', raw=False):
        """-> for every tick, {camera index: people x 17 x 3}. Every chosen camera is there, perhaps with 0 people."""
        d = np.load(os.path.join(self.root, '%s_%s.npz' % (net, kind)))
        cams = self.camera_subset(cameras)
        out = [{c: [] for c in cams} for _ in self.t]
        kp = d['kp'].astype(float)
        if kind == '2d' and not raw:
            kp[~(kp[..., 2] >= SEEN.get(net.replace('-occ', ''), 0.5))] = np.nan, np.nan, 0
        for i, (t, c) in enumerate(zip(d['tick'], d['cam'])):
            if c in out[t]:
                out[t][c].append(kp[i])
        return [{c: np.array(v).reshape(-1, 17, 3) for c, v in s.items()} for s in out]

    def gt(self):
        return np.load(os.path.join(self.root, 'gt.npz'))['pose'].astype(float)


def write_scene(name, dataset, cameras, K, E, size, t, segment, segment_names, gt):
    root = os.path.join(DATA, name)
    os.makedirs(root, exist_ok=True)
    c, n = len(cameras), len(t)
    K, E, gt = np.asarray(K, float), np.asarray(E, float), np.asarray(gt, float)
    assert K.shape == (c, 3, 3) and E.shape == (c, 4, 4) and gt.shape[0] == n == len(segment) and gt.shape[2:] == (12, 3)
    assert np.allclose(E[:, :3, :3] @ E[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-3)
    json.dump({'dataset': dataset, 'cameras': list(cameras), 'K': K.tolist(), 'E': E.tolist(),
               'size': np.asarray(size, float).tolist(), 't': np.asarray(t, float).tolist(),
               'segment': np.asarray(segment).astype(int).tolist(), 'segment_names': list(segment_names)},
              open(os.path.join(root, 'scene.json'), 'w'))
    np.savez_compressed(os.path.join(root, 'gt.npz'), pose=gt.astype(np.float32))


def write_detections(name, net, kind, tick, cam, score, kp):
    path = os.path.join(DATA, name, '%s_%s' % (net, kind))
    tmp = '%s.%d.tmp.npz' % (path, os.getpid())
    np.savez_compressed(tmp, tick=np.asarray(tick, np.int32),
                        cam=np.asarray(cam, np.int16), score=np.asarray(score, np.float32),
                        kp=np.asarray(kp, np.float32).reshape(-1, 17, 3))
    os.replace(tmp, path + '.npz')


def result_path(scene, method, net, kind, cameras='all'):
    return os.path.join(RESULTS, scene, '%s__%s__%s__%s.npz' % (method, net, kind, cameras))


def save_result(scene, method, net, kind, cameras, frames, seconds):
    """frames: for every tick, a list of (id, 12 x 3). Written whole or not at all."""
    path = result_path(scene, method, net, kind, cameras)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = [(k, i, p) for k, people in enumerate(frames) for i, p in people]
    tmp = '%s.%d.tmp.npz' % (path[:-4], os.getpid())
    np.savez_compressed(tmp, tick=np.array([r[0] for r in rows], np.int32), id=np.array([r[1] for r in rows], np.int64),
                        pose=np.array([r[2] for r in rows], np.float32).reshape(-1, 12, 3), seconds=float(seconds))
    os.replace(tmp, path)


# ----------------- Score -----------------
def score(scene, path, ticks=None):
    """
    Per tick, the estimated people are paired with the annotated ones by the mean distance over the joints they share
    (one to one, up to 0.5 m). Returns the raw sums, which summary() turns into figures: sum them to pool scenes.
    ticks: boolean mask of the ticks to score.
    """
    from scipy.optimize import linear_sum_assignment
    G, d = scene.gt(), np.load(path)
    if len(d['tick']) and d['tick'].max() >= len(G):
        raise ValueError('ticks out of the scene')
    pose, order = d['pose'].astype(float), np.argsort(d['tick'], kind='stable')
    first = np.searchsorted(d['tick'][order], np.arange(len(G) + 1))
    s = dict(gt=0, people=0, matched=0, recall100=0, switches=0, joints_gt=0, pck100=0, pck50=0, joints=0, error=0.,
             seconds=float(d['seconds']), ticks=0, jerk=0., jerk_n=0)
    s['errors'], s['joint_error'], s['joint_n'] = [], np.zeros(12), np.zeros(12)
    last, before = {}, {}
    for t in range(len(G)):
        if t and scene.segment[t] != scene.segment[t - 1]:
            last, before = {}, {}
        if ticks is not None and not ticks[t]:
            continue
        rows = order[first[t]:first[t + 1]]
        g = G[t][np.isfinite(G[t]).all(-1).sum(-1) >= 6] if G.shape[1] else G[t]
        who = np.flatnonzero(np.isfinite(G[t]).all(-1).sum(-1) >= 6)
        p = pose[rows]
        s['ticks'] += 1
        s['gt'] += len(g)
        s['people'] += len(p)
        s['joints_gt'] += int(np.isfinite(g[..., 0]).sum())
        now = {}
        if len(g) and len(p):
            D = np.linalg.norm(g[:, None] - p[None], axis=-1)
            n = np.isfinite(D).sum(-1)
            W = np.where(n >= 3, np.nansum(D, -1) / np.maximum(n, 1), 9.)
            for a, b in zip(*linear_sum_assignment(np.minimum(W, 1.))):
                if W[a, b] > 0.5:
                    continue
                e, k, i = D[a, b], who[a], int(d['id'][rows[b]])
                ok = np.isfinite(e)
                s['matched'] += 1
                s['recall100'] += bool(W[a, b] < 0.1)
                s['pck100'] += int((e[ok] < 0.1).sum())
                s['pck50'] += int((e[ok] < 0.05).sum())
                s['joints'] += int(ok.sum())
                s['error'] += float(e[ok].sum())
                s['errors'].append(e[ok].astype(np.float32))
                s['joint_error'][ok] += e[ok]
                s['joint_n'][ok] += 1
                if i >= 0:
                    s['switches'] += k in last and last[k] != i
                    last[k] = i
                now[k] = (p[b], g[a])
                if k in before and len(before[k]) == 2:
                    (p1, g1), (p0, g0) = before[k]
                    j = np.linalg.norm((p[b] - 2 * p1 + p0) - (g[a] - 2 * g1 + g0), axis=-1)
                    j = j[np.isfinite(j)]
                    s['jerk'] += float(j.sum())
                    s['jerk_n'] += len(j)
        before = {k: [v] + before.get(k, [])[:1] for k, v in now.items()}
    s['errors'] = np.concatenate(s['errors']) if s['errors'] else np.zeros(0, np.float32)
    s['tracks'] = bool(len(d['id']) and (d['id'] >= 0).any())
    return s


def scored(name, path):
    """score() of a result of the scene called so, kept beside it until the result or the ground truth changes."""
    import pickle
    kept = os.path.join(os.path.dirname(path), '.scores', os.path.basename(path)[:-4] + '.pkl')
    newest = max(os.path.getmtime(path), os.path.getmtime(os.path.join(DATA, name, 'gt.npz')))
    if os.path.exists(kept) and os.path.getmtime(kept) >= newest:
        with open(kept, 'rb') as f:
            return pickle.load(f)
    s = score(Scene(name), path)
    os.makedirs(os.path.dirname(kept), exist_ok=True)
    with open('%s.%d' % (kept, os.getpid()), 'wb') as f:
        pickle.dump(s, f)
    os.replace(f.name, kept)
    return s


def pool(scores):
    out = {}
    for k in scores[0]:
        v = [s[k] for s in scores]
        out[k] = np.concatenate(v) if k == 'errors' else all(v) if k == 'tracks' else sum(v)
    return out


def summary(s):
    """
    mpjpe / median: mm, over the joints estimated of the paired people (missing joints do not count: read it with pck).
    pck100, pck50: % of ALL the annotated joints estimated within 100 / 50 mm (a missing joint or person is an error).
    recall: % of annotated people found (mean error under 0.5 m); recall100: under 0.1 m. invalid: % of estimated people
    paired with nobody. f1: of recall and precision. switches: identity changes (None if the method does not track).
    accel: mm per tick^2, mean error of the second difference (jitter). ms: per tick.
    """
    n = lambda a, b: a / b if b else float('nan')   # noqa: E731
    recall, precision = n(s['matched'], s['gt']), n(s['matched'], s['people'])
    return {'mpjpe': 1000 * n(s['error'], s['joints']), 'median': 1000 * float(np.median(s['errors'])) if len(s['errors']) else float('nan'),
            'pck100': 100 * n(s['pck100'], s['joints_gt']), 'pck50': 100 * n(s['pck50'], s['joints_gt']),
            'recall': 100 * recall, 'recall100': 100 * n(s['recall100'], s['gt']), 'invalid': 100 * (1 - precision),
            'f1': 100 * n(2 * recall * precision, recall + precision), 'switches': s['switches'] if s['tracks'] else None,
            'accel': 1000 * n(s['jerk'], s['jerk_n']), 'ms': 1000 * n(s['seconds'], s['ticks'])}


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Score the results of a scene')
    ap.add_argument('scene')
    ap.add_argument('--method', default='')
    ap.add_argument('--ticks', type=int, help='score the first ticks only')
    a = ap.parse_args()
    sc, keys = Scene(a.scene), ['mpjpe', 'median', 'pck100', 'pck50', 'recall', 'recall100', 'invalid', 'f1', 'switches', 'accel', 'ms']
    print('%-46s' % a.scene, ' '.join('%9s' % k for k in keys))
    folder = os.path.join(RESULTS, a.scene)
    for f in sorted(os.listdir(folder)):
        if f.startswith(a.method) and f.endswith('.npz') and '.tmp.' not in f:
            r = summary(score(sc, os.path.join(folder, f), None if a.ticks is None else np.arange(len(sc)) < a.ticks))
            print('%-46s' % f[:-4], ' '.join('%9s' % ('-' if r[k] is None else '%.1f' % r[k]) for k in keys))
