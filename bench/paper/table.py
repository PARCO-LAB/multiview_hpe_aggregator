"""Compare results: python bench/paper/table.py <metric>[,<metric>] <scene>[,<scene>] [--kind 2d|3d] [--net ...] [--cameras all] [--methods a,b] [--joints]

One row per method, one column per scene (and net), the pooled figure last. --joints: mean error (mm) of each joint, pooled.
"""
import argparse
import os

import numpy as np

import common as C


def results(scene, kind=None, net=None, cameras='all'):
    folder = os.path.join(C.RESULTS, scene)
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        p = f[:-4].split('__')
        if f.endswith('.npz') and '.tmp' not in f and len(p) == 4 and kind in (None, p[2]) and net in (None, p[1]) and cameras in (None, p[3]):
            yield p[0], os.path.join(folder, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('metrics')
    ap.add_argument('scenes')
    ap.add_argument('--kind', default='2d')
    ap.add_argument('--nets', default=','.join(C.NETS))
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--methods')
    ap.add_argument('--joints', action='store_true')
    a = ap.parse_args()
    scenes, nets, cols, table = a.scenes.split(','), a.nets.split(','), [], {}
    for s in scenes:
        scene = C.Scene(s)
        for n in nets:
            r = dict(results(s, a.kind, n, a.cameras))
            if r:
                cols.append('%s/%s' % (s.replace('panoptic_', ''), n))
            for m, path in r.items():
                if not a.methods or m in a.methods.split(','):
                    table.setdefault(m, {})[cols[-1]] = C.score(scene, path)
    for metric in a.metrics.split(','):
        print('%-26s' % metric, ' '.join('%18s' % c[-18:] for c in cols), '%8s' % 'POOLED')
        for m, r in table.items():
            v = [C.summary(r[c])[metric] if c in r else None for c in cols]
            p = C.summary(C.pool([r[c] for c in cols]))[metric] if all(c in r for c in cols) else None
            print('%-26s' % m, ' '.join('%18s' % ('-' if x is None else '%.1f' % x) for x in v), '%8s' % ('-' if p is None else '%.1f' % p))
    if a.joints:
        print('%-26s' % 'joints (mm)', ' '.join('%7s' % j.replace('left_', 'l').replace('right_', 'r')[:7] for j in C.JOINTS))
        for m, r in table.items():
            if all(c in r for c in cols):
                p = C.pool([r[c] for c in cols])
                print('%-26s' % m, ' '.join('%7.1f' % (1000 * x) for x in p['joint_error'] / np.maximum(p['joint_n'], 1)))


if __name__ == '__main__':
    main()
