"""Error (mm) of each joint by the number of cameras whose network sees it at that tick: 0 = hidden, 1, 2, 3 or more.

    python bench/paper/visibility.py <scene,scene> <net,net> <2d|3d> <cameras,cameras> <method> [<method> ...] [--ticks N]

Every method is scored on the same joints: those of the people that all of them find (paired as in common.score).
"""
import argparse
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLASSES = ['hidden', '1 camera', '2 cameras', '3 or more']


def views(scene, G, net, cameras):
    """T x P x 12: cameras that see each joint of each annotated person (its detection: the closest one, median within 60 px)"""
    n, snap, P = np.zeros(G.shape[:3], int), scene.snapshots(net, '2d', cameras), scene.P
    H = np.concatenate([G, np.ones(G.shape[:-1] + (1,))], -1)
    for c in scene.camera_subset(cameras):
        x = H @ P[c].T
        x = x[..., :2] / x[..., 2:]
        for t in range(len(G)):
            k = snap[t][c]
            if len(k):
                d = np.linalg.norm(x[t][:, None] - k[None, :, 5:, :2], axis=-1)
                m = np.where(np.isfinite(d).sum(-1) >= 3, np.nanmedian(d, -1), 1e9)
                for p, i in zip(*linear_sum_assignment(np.minimum(m, 60))):
                    if m[p, i] < 60:
                        n[t, p] += np.isfinite(k[i, 5:, 0])
    return n


def errors(G, path):
    d, E = np.load(path), np.full(G.shape[:3], np.nan)
    order = np.argsort(d['tick'], kind='stable')
    first, pose = np.searchsorted(d['tick'][order], np.arange(len(G) + 1)), d['pose'].astype(float)
    for t in range(len(G)):
        p = pose[order[first[t]:first[t + 1]]]
        if len(p):
            D = np.linalg.norm(G[t][:, None] - p[None], axis=-1)
            W = np.where(np.isfinite(D).sum(-1) >= 3, np.nanmean(D, -1), 9.)
            for a, b in zip(*linear_sum_assignment(np.minimum(W, 1))):
                if W[a, b] < 0.5:
                    E[t, a] = D[a, b]
    return E


def collect(scenes, nets, kind, cameras, methods, ticks=None):
    """-> methods x N errors (m) and N numbers of views, joints of the people found by every method"""
    out, seen = [], []
    for s in scenes:
        scene = C.Scene(s)
        G = scene.gt()[:ticks]
        for net in nets:
            paths = [C.result_path(s, m, net, kind, cameras) for m in methods]
            if not all(map(os.path.exists, paths)):
                continue
            E = np.array([errors(G, p) for p in paths])
            ok = np.isfinite(E).any(-1).all(0)[..., None] & np.isfinite(G[..., 0])
            out.append(E[:, ok])
            seen.append(views(scene, G, net, cameras)[ok])
    return np.concatenate(out, 1), np.concatenate(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes')
    ap.add_argument('nets')
    ap.add_argument('kind')
    ap.add_argument('cameras')
    ap.add_argument('methods', nargs='+')
    ap.add_argument('--ticks', type=int)
    a = ap.parse_args()
    for cams in a.cameras.split(','):
        E, n = collect(a.scenes.split(','), a.nets.split(','), a.kind, cams, a.methods, a.ticks)
        k = np.minimum(n, 3)
        print('%-26s' % cams, ' | '.join('%-22s' % ('%s %d' % (c, (k == i).sum())) for i, c in enumerate(CLASSES)), '| all: mean median')
        for m, e in zip(a.methods, E):
            f = [e[k == i] for i in range(4)]
            print('%-26s' % m, ' | '.join('%6.1f mm, given %4.0f%% ' % (1000 * np.nanmean(x), 100 * np.isfinite(x).mean()) if len(x) else '%-22s' % '-' for x in f),
                  '| %.1f %.1f' % (1000 * np.nanmean(e), 1000 * np.nanmedian(e)))


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore')
    main()
