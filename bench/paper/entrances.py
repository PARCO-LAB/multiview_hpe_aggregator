"""How long a person who enters stays out of the output of each method, with two cameras; and when the first camera detects them.

    .venv/bin/python bench/paper/entrances.py [--net vitpose]

Entrance: a person annotated for the first time more than 1 s after the start of a segment. Found: a skeleton within 0.5 m
(mean over the joints). Seen: at least 5 joints detected by at least one camera (visibility.views, which uses the ground truth).
A person never found counts for all the time they were there.
"""
import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from guard import TWO, cameras_of  # noqa: E402
from visibility import views  # noqa: E402

SCENES = ['dev_haggling', 'dev_sports', 'panoptic_haggling', 'panoptic_ultimatum', 'panoptic_haggling2', 'panoptic_ultimatum2', 'campus']
METHODS = ['mapik3', 'mapik2', 'kwon', 'pose2sim', 'rpt', 'mvpose']


def delays(name, net, cameras):
    scene = C.Scene(name)
    G, t = scene.gt(), scene.t / 1000
    there, seen, events = np.isfinite(G).all(-1).sum(-1) >= 6, (views(scene, G, net, cameras) > 0).sum(-1) >= 5, []
    for s in np.unique(scene.segment):
        k = np.flatnonzero(scene.segment == s)
        for p in range(G.shape[1]):
            a = k[there[k, p]]
            if len(a) and t[a[0]] - t[k[0]] > 1:
                events.append((p, a))
    first = lambda a, ok: t[a[ok][0] if ok.any() else a[-1]] - t[a[0]]      # noqa: E731
    out = {'one camera': [first(a, seen[a, p]) for p, a in events]}
    for m in METHODS:
        path = C.result_path(name, m, net, '2d', cameras)
        if os.path.exists(path):
            d = dict(np.load(path))
            out[m] = []
            for p, a in events:
                ok = np.zeros(len(a), bool)
                for i, f in enumerate(a):
                    e = np.linalg.norm(d['pose'][d['tick'] == f] - G[f, p], axis=-1)
                    ok[i] = len(e) and np.where(np.isfinite(e).sum(-1) >= 3, np.nanmean(e, -1), 9).min() < .5
                    if ok[i]:
                        break
                out[m].append(first(a, ok))
    return out


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', default='vitpose')
    net = ap.parse_args().net
    print('| scene | entrances | one camera sees them | %s |  (seconds, mean and max over the pairs of cameras)' % ' | '.join(METHODS))
    for s in SCENES:
        sets = [c for c in (cameras_of(s, '2d') if s == 'campus' else TWO) if c.count('+') == 1]
        r = [delays(s, net, c) for c in sets]
        if r[0]['one camera']:
            cell = {m: np.concatenate([x[m] for x in r if m in x]) for m in ['one camera'] + METHODS if any(m in x for x in r)}
            print('| %s | %d | %s |' % (s, len(r[0]['one camera']), ' | '.join('%.1f (%.1f)%s' % (
                cell[m].mean(), cell[m].max(), '' if sum(m in x for x in r) == len(r) else ' %d/%d' % (sum(m in x for x in r), len(r))) if m in cell else '–' for m in ['one camera'] + METHODS)))
