"""Score of a method that sees with one camera only: how far wrong in distance, how far aside, and in posture.

    .venv/bin/python bench/paper/one_camera.py panoptic_ultimatum --cameras k6,k8,k10 [--method mapik3] [--net vitpose] [--kind 2d]

Only the people in view of the camera count (8 joints in the image). They are paired up to 1 m of mean error, not 0.5 as in
common.score, which would hide the errors in distance. Columns, mm: mean and median error; joints within 10 and 20 cm (%, a missing
person is an error); people found; estimated people paired with nobody; error of the distance from the camera, error aside; error
once the hips coincide, and once position, rotation and size are aligned (the posture alone).
Multi-HMR by itself: methods/cometh.py <scene> --net multihmr --kind 3d --method mean --cameras k6, then --method mean --kind 3d here.
"""
import argparse
import os
import sys
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def aligned(a, b):
    """Mean error of a on b after the best similarity"""
    x, y = a - a.mean(0), b - b.mean(0)
    U, s, V = np.linalg.svd(x.T @ y)
    d = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    return np.linalg.norm((s * d).sum() / (x**2).sum() * x @ (U * d @ V) - y, axis=1).mean()


def score(name, method, net, kind, camera, gate=1.):
    scene = C.Scene(name)
    G, d, c = scene.gt(), np.load(C.result_path(name, method, net, kind, camera)), scene.camera_subset(camera)[0]
    R, o = scene.E[c][:3, :3], scene.E[c][:3, 3]
    x = (G - o) @ R
    uv = x @ scene.K[c].T
    uv = uv[..., :2] / uv[..., 2:]
    inside = ((x[..., 2] > .3) & (uv >= 0).all(-1) & (uv < scene.size[c]).all(-1)).sum(-1) >= 8
    first = np.searchsorted(d['tick'], np.arange(len(G) + 1))
    s = dict(people=0, found=0, given=0, alone=0, joints=0, error=[], far=[], aside=[], hips=[], posture=[])
    for t in range(0, len(G), 3 if len(G) < 2000 else 15):
        p, who = d['pose'][first[t]:first[t + 1]].astype(float), np.flatnonzero(np.isfinite(G[t, :, :, 0]).sum(-1) >= 6)
        g, seen = G[t][who], inside[t][who]
        s['people'] += seen.sum()
        s['joints'] += np.isfinite(g[seen][..., 0]).sum()
        s['given'] += len(p)
        s['alone'] += len(p)
        if not len(p) or not len(g):
            continue
        W = np.nanmean(np.linalg.norm(g[:, None] - p[None], axis=-1), -1)
        for i, j in zip(*linear_sum_assignment(np.minimum(W, gate))):
            if W[i, j] >= gate:
                continue
            s['alone'] -= 1
            if not seen[i]:
                continue
            e, ray = p[j] - g[i], g[i] - o
            ok, ray = np.isfinite(e[:, 0]), ray / np.linalg.norm(ray, axis=-1, keepdims=True)
            along = (e * ray).sum(-1)
            s['found'] += 1
            s['error'] += np.linalg.norm(e, axis=-1)[ok].tolist()
            s['far'].append(abs(np.nanmean(along)))
            s['aside'] += np.linalg.norm(e - along[:, None] * ray, axis=-1)[ok].tolist()
            if ok[6:8].all():
                s['hips'] += np.linalg.norm(e - e[6:8].mean(0), axis=-1)[ok].tolist()
            s['posture'].append(aligned(p[j][ok], g[i][ok]))
    return s


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--cameras', required=True, help='one at a time, then together: k6,k8,k10')
    ap.add_argument('--method', default='mapik3')
    ap.add_argument('--net', default='vitpose')
    ap.add_argument('--kind', default='2d')
    a = ap.parse_args()
    print('| scene | mean | median | <10 cm | <20 cm | found | alone | distance | aside | from the hips | posture |\n|' + '---|' * 11)
    for name in a.scenes:
        r = [score(name, a.method, a.net, a.kind, c) for c in a.cameras.split(',')]
        s = {k: sum((x[k] for x in r), [] if isinstance(r[0][k], list) else 0) for k in r[0]}
        e, mm = np.array(s['error']), lambda k: 1000 * np.mean(s[k])
        print('| %s | %.0f | %.0f | %.1f | %.1f | %.1f | %.1f | %.0f | %.0f | %.0f | %.0f |' % (
            name, mm('error'), 1000 * np.median(e), 100 * (e < .1).sum() / s['joints'], 100 * (e < .2).sum() / s['joints'],
            100 * s['found'] / s['people'], 100 * s['alone'] / max(s['given'], 1), mm('far'), mm('aside'), mm('hips'), mm('posture')))


if __name__ == '__main__':
    main()
