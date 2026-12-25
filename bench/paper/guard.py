"""A virtual robot that must stop when a person is near, or will be within 0.4 s: how often it stops for nothing, at the same safety.

    .venv/bin/python bench/paper/guard.py cross                      # dev scenes, each one with the parameters of the others
    .venv/bin/python bench/paper/guard.py fit                        # on all the dev scenes -> guard.json
    .venv/bin/python bench/paper/guard.py test <group> ... [--methods rpt,pose2sim]     # see GROUPS

Unlike calibration.py, which measures the error of the people found, here every person of the ground truth counts, those that
the method does not give too: for a robot they are the worst error.

The robot is a point, in Q random places of the scene. Danger: a joint of anybody is within R of it now or in the next 0.4 s
(the time to stop). The system knows regions around the predicted joints, position + g v h with a spread, and stops the robot
when the distance of the closest region from R is under k standard deviations towards the robot. The threshold k moves along
the curve of dangers missed vs useless stops; methods are compared at the same share of dangers missed.

Spread of a joint at the horizon h (one-sided, Student t is only used to fit):
- fixed: the same for all, no prediction (the usual margin); fixed+v: predicted with the velocity;
- views: base[v]^2 + (h (a + b |v|))^2, v = cameras that see the joint;
- cal: s[v] S + base^2 + (h (a + b |v|))^2, S = covariance of the method (COMETH only).

+1: also the people that only one camera sees, whom no skeleton explains. Triangulation cannot place them, but the apparent
length of the limbs and the ankles on the floor tell the distance within a few percent: a region long in the direction of the
sight, short across. The method 'cameras' has nothing else: each camera on its own, no fusion. The method 'unproven' has no skeleton at
all: it stops near every place that no camera proves free (the cautious rule of the safety systems). Everything that is learned (g, a, b, base, s, distance) comes from the dev scenes.
"""
import argparse
import json
import math
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import ndimage, optimize, special
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

R, Q, STEPS, SECONDS = .5, 120, (0, 1, 2, 3), .4                       # horizons: STEPS / 3 of SECONDS
START, EVERY = 1., 3                                                    # s left out of each recording; ticks scored: 1 of EVERY
DEV = ['dev_haggling', 'dev_sports', 'dev_build', 'dev_ultimatum']
ONE, TWO, MORE = ['k6', 'k8', 'k10'], ['k6+k10', 'k6+k8', 'k7+k9', 'k8+k10'], ['k6+k8+k10', 'k6+k7+k8+k9+k10']
NEW = ['panoptic_haggling2', 'panoptic_ultimatum2']    # nobody had run anything on them, nor on campus, before guard.json
GROUPS = {'dev': DEV, 'new': NEW, 'seen': ['panoptic_haggling', 'panoptic_ultimatum', 'panoptic_office1', 'panoptic_office2'], 'campus': ['campus'], **{s: [s] for s in NEW}}
MODELS = ['fixed', 'fixed+v', 'views', 'cal']
LIMBS = [((0, 1), (6, 7), .50), ((6,), (8,), .42), ((7,), (9,), .42), ((8,), (10,), .42), ((9,), (11,), .42), ((0,), (2,), .29),
         ((1,), (3,), .29), ((2,), (4,), .25), ((3,), (5,), .25), ((0,), (1,), .34)]        # JOINTS, m
MISSED = (5, 2, 1)                                                      # % of the dangers, where the curves are compared
MONITORED = False       # the robot only where at least one of the cameras sees it (--monitored)
OUT = os.path.join(C.HERE, 'guard.json')


# ----------------- What the system knows -----------------
def output(job):
    """The result of a method with, for each row, velocity of the joints (0.35 s of its own past), covariance, cameras."""
    name, method, net, kind, cameras = job
    if method in ('cameras', 'unproven'):
        n = len(C.Scene(name))
        return dict(pose=np.zeros((0, 12, 3)), tick=np.zeros(0, int), velocity=np.zeros((0, 12, 3)), first=np.zeros(n + 1, int),
                    cov=np.zeros((0, 12, 3, 3)), views=np.zeros((0, 12), int))
    path = C.result_path(name, method, net, kind, cameras)
    if not os.path.exists(path):
        return None
    scene, d = C.Scene(name), dict(np.load(path))
    order = np.argsort(d['tick'], kind='stable')
    pose, tick, who = d['pose'][order].astype(float), d['tick'][order], d['id'][order]
    r = dict(pose=pose, tick=tick, velocity=np.zeros_like(pose), first=np.searchsorted(tick, np.arange(len(scene) + 1)))
    past, t = {}, scene.t / 1000
    for i, k in enumerate(tick):
        if who[i] < 0:
            continue
        p = past.setdefault((scene.segment[k], who[i]), [])
        p.append((t[k], pose[i]))
        p[:] = [x for x in p if t[k] - x[0] <= .35]
        if len(p) > 1:
            a = np.array([x[0] for x in p]) - np.mean([x[0] for x in p])
            r['velocity'][i] = np.nan_to_num(np.tensordot(a, np.array([x[1] for x in p]), 1) / (a @ a))
    u = path[:-4] + '.cov.npz'
    if os.path.exists(u):
        u = dict(np.load(u))
        r['cov'] = u['cov'][order].astype(float) + (1.5 * u['age'][order].astype(float))[:, None, None, None]**2 * np.eye(3)
        r['views'] = np.minimum(u['views'][order], 3).astype(int)
    return r


def ahead(scene, steps):
    """Ticks of the horizons"""
    return [int(round(h / STEPS[-1] * SECONDS * 1000 / np.median(np.diff(scene.t[scene.segment == scene.segment[0]])))) for h in steps]


def pairs(job):
    """Errors at each horizon of the people found (before any prediction), for the fit: e, velocity, cov, views, horizon"""
    r, scene = output(job), C.Scene(job[0])
    if r is None:
        return None
    G, rng, out = scene.gt(), np.random.default_rng(0), []
    owner = np.full(len(r['tick']), -1)
    for t in range(len(G)):
        i = np.arange(r['first'][t], r['first'][t + 1])
        if len(i):
            D = np.linalg.norm(G[t][:, None] - r['pose'][i][None], axis=-1)
            W = np.where(np.isfinite(D).sum(-1) >= 3, np.nanmean(D, -1), 9.)
            for a, b in zip(*linear_sum_assignment(np.minimum(W, 1))):
                if W[a, b] < .5:
                    owner[i[b]] = a
    i = np.flatnonzero(owner >= 0)
    for k, h in enumerate(ahead(scene, STEPS)):
        t = r['tick'][i] + h
        ok = t < len(G)
        ok[ok] &= scene.segment[t[ok]] == scene.segment[r['tick'][i][ok]]
        e = r['pose'][i[ok]] - G[t[ok], owner[i[ok]]]
        a, j = np.nonzero(np.isfinite(e).all(-1) & np.isfinite(r['cov'][i[ok]]).all((-1, -2)))
        pick = rng.integers(0, len(a), 400)
        a, j = a[pick], j[pick]
        b = i[ok][a]
        out.append((e[a, j], r['velocity'][b, j], r['cov'][b, j], r['views'][b, j], np.full(len(a), k)))
    return [np.concatenate(x) for x in zip(*out)]


# ----------------- A person in one camera -----------------
def distance_clues(k, K, E):
    """12 x 3 pixels -> depths told by the two longest limbs and by the ankles on the floor (NaN: not seen)"""
    d = np.c_[k[:, :2], np.ones(12)] @ np.linalg.inv(K).T
    z = [L / max(np.linalg.norm(d[list(a)].mean(0) - d[list(b)].mean(0)), 1e-3) for a, b, L in LIMBS if np.isfinite(d[list(a + b), 0]).all()]
    if len(z) < 2:
        return None
    z, down = np.sort(z), (d @ E[:3, :3].T)[10:, 2]
    floor = [(.08 - E[2, 3]) / x for x in down if x < -1e-3]
    return z[0], z[1], min(floor) if floor else np.nan


def distance_terms(q):
    a, b, f = np.log(np.asarray(q, float)).T
    far = np.abs(f - b)
    ok = far <= .4                                                      # else the feet are not on the floor, or not the feet
    return b, np.stack([np.ones(len(b)), a - b, ok * 1., np.where(ok, f - b, 0)], 1), ok


def distance_data(job):
    scene, net = C.Scene(job[0]), job[1]
    G, snap, out = scene.gt(), scene.snapshots(net, '2d'), []
    for t in range(0, len(G), 5):
        for c, k in snap[t].items():
            if len(k):
                x = (G[t] - scene.E[c][:3, 3]) @ scene.E[c][:3, :3]
                uv = x @ scene.K[c].T
                D = np.linalg.norm((uv[..., :2] / uv[..., 2:])[:, None] - k[None, :, 5:, :2], axis=-1)
                D = np.where(np.isfinite(D).sum(-1) >= 3, np.nanmedian(D, -1), 1e9)
                for p, i in zip(*linear_sum_assignment(np.minimum(D, 30))):
                    q = distance_clues(k[i, 5:], scene.K[c], scene.E[c]) if D[p, i] < 30 else None
                    if q:
                        out.append((*q, np.nanmean(x[p, :, 2])))
    return np.array(out)


def fit_distance(data):
    q = np.concatenate(data)
    b, X, ok = distance_terms(q[:, :3])
    y = np.log(q[:, 3]) - b
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(10):                                                 # least absolute error
        s = 1 / np.sqrt(np.maximum(np.abs(y - X @ w), .02))
        w = np.linalg.lstsq(X * s[:, None], y * s, rcond=None)[0]
    e = np.abs(y - X @ w)
    return dict(w=w.tolist(), sd=[float(np.quantile(e[g], .9) / 1.64) for g in (ok, ~ok)])


def alone(job, r, par, gate=.3):
    """People of one camera whom no skeleton explains -> {tick: [(points 12 x 3, covariances 12 x 3 x 3)]}"""
    name, _, net, _, cameras = job
    scene, out = C.Scene(name), {}
    for t, snap in enumerate(scene.snapshots(net, '2d', cameras)):
        X = r['pose'][r['first'][t]:r['first'][t + 1]]
        for c, k in snap.items():
            K, E = scene.K[c], scene.E[c]
            new = np.ones(len(k), bool)
            if len(k) and len(X):
                x = (X - E[:3, 3]) @ E[:3, :3]
                uv = x @ K.T
                D = np.linalg.norm((uv[..., :2] / uv[..., 2:])[:, None] - k[None, :, 5:, :2], axis=-1) * x[:, None, :, 2] / K[0, 0]
                D = np.where(np.isfinite(D).sum(-1) >= 3, np.nanmedian(D, -1), 9.)
                new = D.min(0) > gate
            for i in np.flatnonzero(new):
                q = distance_clues(k[i, 5:], K, E)
                if q is None:
                    continue
                b, T, ok = distance_terms([q])
                z = float(np.exp(b + T @ np.array(par['w']))[0])
                ray = z * np.c_[k[i, 5:, :2], np.ones(12)] @ np.linalg.inv(K).T @ E[:3, :3].T
                seen = np.isfinite(ray[:, 0])
                ray[~seen] = np.nanmean(ray, 0)
                u = ray / np.linalg.norm(ray, axis=1, keepdims=True)
                side = np.where(seen, .06, .35)**2 + (.6 * SECONDS)**2      # speed unknown: 0.6 m/s
                out.setdefault(t, []).append((ray + E[:3, 3], side[:, None, None] * np.eye(3)
                                              + (z * par['sd'][0 if ok[0] else 1])**2 * u[:, :, None] * u[:, None]))
    return out


# ----------------- Space that no camera proves free -----------------
def in_view(scene, c, x):
    """Which points (N x 3) are inside the image of the camera c, and their pixels"""
    x = (x - scene.E[c][:3, 3]) @ scene.E[c][:3, :3]
    uv = x @ scene.K[c].T
    uv = uv[:, :2] / uv[:, 2:]
    return (x[:, 2] > .1) & (uv >= 0).all(1) & (uv < scene.size[c]).all(1), uv


def unproven(job, q, ticks, step=.1, height=2., wider=.15):
    """
    The cautious rule of the safety systems (what is not seen to be free is occupied), without any skeleton: a voxel is free if a
    camera sees it outside the boxes around the people it detects. The others may hide someone: people, their shadow behind them,
    and what is outside every view. Returns the distance (ticks x Q, m) of each q from the closest of them.
    """
    scene, net, cams = C.Scene(job[0]), job[2], C.Scene(job[0]).camera_subset(job[4])
    lo = np.append(q[:, :2].min(0), 0)
    n = np.ceil((np.append(q[:, :2].max(0), height) - lo) / step).astype(int) + 1
    grid = np.stack(np.meshgrid(*[lo[i] + step * np.arange(n[i]) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    views = {}
    for c in cams:
        seen, uv = in_view(scene, c, grid)
        views[c] = np.flatnonzero(seen), uv[seen]
    at = np.clip(np.rint((q - lo) / step).astype(int), 0, n - 1)
    snapshots, out = scene.snapshots(net, '2d', job[4]), []
    for t in ticks:
        occupied = np.ones(len(grid), bool)
        for c, (seen, uv) in views.items():
            covered = np.zeros(len(seen), bool)
            for k in snapshots[t][c]:
                a, b = np.nanmin(k[:, :2], 0), np.nanmax(k[:, :2], 0)
                if np.isfinite(a).all():
                    m = wider * max(b - a)
                    covered |= ((uv >= a - m) & (uv <= b + m)).all(1)
            occupied[seen[~covered]] = False
        occupied = occupied.reshape(n)
        d = ndimage.distance_transform_edt(~occupied) * step if occupied.any() else np.full(n, 99.)
        out.append(d[tuple(at.T)])
    return np.array(out)


# ----------------- Spread -----------------
def fit_spread(data):
    e, V, S, n, k = (np.concatenate(x) for x in zip(*data))
    seconds, gain = np.array(STEPS) / STEPS[-1] * SECONDS, [0.]
    for i in range(1, len(STEPS)):
        q = k == i
        gain.append(float(-(V[q] * e[q]).sum() / (V[q]**2).sum() / seconds[i]))
    h = seconds[k]
    e, speed, out = e + (np.array(gain)[k] * h)[:, None] * V, np.minimum(np.linalg.norm(V, axis=1), 3), dict(gain=gain)
    for m in ('views', 'cal'):
        def unpack(p):
            p = np.exp(np.clip(p, -8, 8))
            return dict(base=p[:4].tolist() if m == 'views' else [p[4]] * 4, scale=[0.] * 4 if m == 'views' else p[:4].tolist(), a=p[5], b=p[6]), p[7] + 1

        def cost(p):
            q, dof = unpack(p)
            M = spread(q, S, n, speed, h)
            z = np.einsum('ni,ni->n', e, np.linalg.solve(M, e[:, :, None])[:, :, 0])
            like = special.gammaln((dof + 3) / 2) - special.gammaln(dof / 2) - 1.5 * np.log(dof * np.pi) - np.linalg.slogdet(M)[1] / 2 - (dof + 3) / 2 * np.log1p(z / dof)
            return -like.mean() + 1e-4 * np.square(p).sum()
        x = optimize.minimize(cost, [-3.] * 4 + [-3.5, -2, -1, 1] if m == 'views' else [-1.] * 4 + [-3.5, -2, -1, 1], method='L-BFGS-B').x
        out[m] = {a: np.asarray(b, float).tolist() for a, b in unpack(x)[0].items()}
    return out


def spread(p, S, n, speed, h):
    v = np.array(p['base'])[n]**2 + (h * (p['a'] + p['b'] * speed))**2
    return np.array(p['scale'])[n][:, None, None] * S + v[:, None, None] * np.eye(3)


# ----------------- The robot -----------------
def reach(q, x, M=None):
    """Of the closest of the points x (NaN: missing) from each q: distance beyond R, in standard deviations towards q (M None: in metres)"""
    w = q[:, None] - x[None]
    n = np.linalg.norm(w, axis=-1)
    d = n - R
    if M is not None:
        d = d / np.sqrt(np.einsum('qni,nij,qnj->qn', w, M, w, optimize=True)) * n
    return np.nan_to_num(d, nan=np.inf).min(1)


def simulate(a):
    """-> job, {(model, single): scores}, danger, danger only from people that the method does not give"""
    job, par = a
    r, scene = output(job), C.Scene(job[0])
    if r is None:
        return None
    G, rng = scene.gt(), np.random.default_rng(0)
    X, H = G[np.isfinite(G[..., 0])], ahead(scene, STEPS)
    q = rng.uniform(X.min(0) - 1, X.max(0) + 1, (Q, 3))
    q[:, 2] = rng.uniform(.6, 1.4, Q)
    if MONITORED:                                                       # as many, but only where the robot is in view of a camera
        q = np.concatenate([q] + [np.c_[rng.uniform(X.min(0)[:2] - 1, X.max(0)[:2] + 1, (Q, 2)), rng.uniform(.6, 1.4, Q)] for _ in range(20)])
        q = q[np.any([in_view(scene, c, q)[0] for c in scene.camera_subset(job[4])], 0)][:Q]
    near = np.nan_to_num(np.linalg.norm(G[None] - q[:, None, None, None], axis=-1), nan=99.).min(3) < R      # Q x T x P
    begin = np.array([scene.t[scene.segment == s][0] for s in scene.segment])
    ticks = np.flatnonzero(scene.t - begin >= START * 1000)[::EVERY]
    one, scores, danger, absent = alone(job, r, par['distance']), {}, [], []
    models = [m for m in MODELS if m != 'cal' and m != 'views' or 'cov' in r]
    if job[1] == 'unproven':
        models, one = [], {}
        scores['unproven', 0] = unproven(job, q, ticks) - R
    seconds = np.array(STEPS) / STEPS[-1] * SECONDS
    for t in ticks:
        end = min(t + H[-1] + 1, np.flatnonzero(scene.segment == scene.segment[t])[-1] + 1)
        soon = near[:, t:end].any(1)
        i = slice(r['first'][t], r['first'][t + 1])
        x, v = r['pose'][i].reshape(-1, 3), r['velocity'][i].reshape(-1, 3)
        given = np.zeros(G.shape[1], bool)
        if len(x):
            D = np.linalg.norm(G[t][:, None] - r['pose'][i][None], axis=-1)
            given = np.where(np.isfinite(D).sum(-1) >= 3, np.nanmean(D, -1), 9.).min(1) < .5
        danger.append(soon.any(1)), absent.append(soon.any(1) & ~soon[:, given].any(1))
        for m in models:
            s = np.full(Q, np.inf)
            if len(x):
                for k in range(len(STEPS)) if m != 'fixed' else [0]:
                    M = None
                    if m in ('views', 'cal'):
                        S, n = r['cov'][i].reshape(-1, 3, 3), r['views'][i].reshape(-1)
                        M = spread(par[m], np.where(np.isfinite(S), S, .04 * np.eye(3)), n, np.minimum(np.linalg.norm(v, axis=1), 3), seconds[k])
                    s = np.minimum(s, reach(q, x + par['gain'][k] * seconds[k] * v, M))
            scores.setdefault((m, 0), []).append(s)
            for y, M in one.get(t, []):
                s = np.minimum(s, reach(q, y, M if m in ('views', 'cal') else None))
            scores.setdefault((m, 1), []).append(s)
    return job, {k: np.array(v, np.float32) for k, v in scores.items()}, np.array(danger), np.array(absent)


def useless(s, danger, missed):
    """% of the safe time in which the robot is stopped, with the threshold that misses that % of the dangers; and that threshold"""
    a, k = np.sort(s[danger]), int(math.ceil(danger.sum() * (1 - missed / 100))) - 1
    return 100 * (s[~danger] <= a[k]).mean(), float(a[k])


def table(title, runs, thresholds=None):
    danger, absent = (np.concatenate([x[i].ravel() for x in runs]) for i in (2, 3))
    print('\n**%s**: %d runs, a person near %.1f%% of the time, in %.1f%% of these only people that the method does not give' % (
        title, len(runs), 100 * danger.mean(), 100 * absent.sum() / danger.sum()))
    print('| useless stops (%%) when it misses | %s | never covered |%s\n|%s' % (
        ' | '.join('%d%%' % m for m in MISSED), ' with the dev threshold for 1%: missed | useless |' if thresholds else '', '---|' * (len(MISSED) + 2 + 2 * bool(thresholds))))
    for k in runs[0][1]:
        s = np.concatenate([x[1][k].ravel() for x in runs])
        u = [useless(s, danger, m) for m in MISSED]
        row = ' | '.join('%.1f' % x[0] if np.isfinite(x[1]) else 'never' for x in u) + ' | %.2f%% |' % (100 * np.isinf(s[danger]).mean())
        if thresholds and (th := thresholds.get('%s%d' % k)) is not None:
            row += ' %.1f%% | %.1f |' % (100 * (s[danger] > th).mean(), 100 * (s[~danger] <= th).mean())
        print('| %s%s | %s' % (k[0], ' +1' * k[1], row))


def parameters(scenes, pool, kind, method='mapik2'):
    nets = ('yolo26s', 'vitpose')
    d = pool.map(pairs, [(s, method, n, kind, c) for s in scenes for n in nets for c in cameras_of(s, kind)])
    par = fit_spread([x for x in d if x])
    par['distance'] = fit_distance(pool.map(distance_data, [(s, n) for s in scenes for n in nets]))
    return par


def cameras_of(scene, kind):
    """The sets of cameras that exist for these results. 3D: fewer were run."""
    if scene.startswith('dev'):
        return (ONE + TWO if kind == '2d' else ['k6+k10']) + ['k6+k8+k10', 'all']
    if scene == 'campus':
        names = C.Scene(scene).cameras
        return names + ['+'.join(names[:i] + names[i + 1:]) for i in range(3)] + ['all'] if kind == '2d' else []
    return ONE + TWO + MORE if kind == '2d' else ['k6+k10', 'k6+k8+k10', MORE[-1]]


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['cross', 'fit', 'test'])
    ap.add_argument('groups', nargs='*')
    ap.add_argument('--methods', default='mapik2', help='cross, fit: the only one')
    ap.add_argument('--kinds', default='2d,3d')
    ap.add_argument('--nets', help='default: yolo26s (dev) or yolo26x, vitpose')
    ap.add_argument('--monitored', action='store_true', help='robot only in the places that at least one camera sees')
    a = ap.parse_args()
    global MONITORED
    MONITORED = a.monitored
    nets = a.nets.split(',') if a.nets else ['yolo26x' if a.command == 'test' else 'yolo26s', 'vitpose']
    group = lambda x: 'more' if x[0][4] == 'all' else ('one', 'two', 'more')[min(x[0][4].count('+'), 2)]     # noqa: E731
    known = json.load(open(OUT)) if os.path.exists(OUT) else {}
    with Pool(6) as pool:
        for kind in a.kinds.split(','):
            ours = a.methods if a.command != 'test' else 'mapik2'

            def run(scenes, par, method=ours):
                jobs = [((s, method, n, kind, c), par) for s in scenes for n in nets for c in cameras_of(s, kind)]
                return [x for x in pool.map(simulate, jobs, chunksize=1) if x]

            def limits(runs):
                out = {}
                for name, r in ((g, [x for x in runs if group(x) == g]) for g in ('one', 'two', 'more')):
                    if not r:
                        continue
                    danger = np.concatenate([x[2].ravel() for x in r])
                    out[name] = {'%s%d' % k: useless(np.concatenate([x[1][k].ravel() for x in r]), danger, 1)[1] for k in r[0][1]}
                return out
            if a.command == 'cross':
                fold = {s: parameters([x for x in DEV if x != s], pool, kind, ours) for s in DEV}
                runs = {s: run([s], fold[s]) for s in DEV}
                for name in ('one', 'two', 'more'):
                    for s in DEV:
                        r = [x for x in runs[s] if group(x) == name]
                        if r:
                            others = limits([x for k in DEV if k != s for x in runs[k]]).get(name)
                            table('%s, %s, %s cameras' % (s, kind, name), r, others)
                    r = [x for s in DEV for x in runs[s] if group(x) == name]
                    if r:
                        table('dev, %s, %s cameras' % (kind, name), r)
            elif a.command == 'fit':
                key = kind if ours == 'mapik2' else kind + ':' + ours
                known[key] = parameters(DEV, pool, kind, ours)
                known[key]['threshold'] = limits(run(DEV, known[key]))
                json.dump(known, open(OUT, 'w'), indent=1)
            else:
                for g in a.groups:
                    for method in a.methods.split(','):
                        own = known.get(kind + ':' + method, known[kind])       # the others: those of mapik2
                        runs = run(GROUPS[g], own, method)
                        for name in ('one', 'two', 'more'):
                            r = [x for x in runs if group(x) == name]
                            if r:
                                table('%s, %s, %s, %s cameras' % (g, method, kind, name), r,
                                      own['threshold'].get(name) if method == 'mapik2' or kind + ':' + method in known else None)


if __name__ == '__main__':
    main()
