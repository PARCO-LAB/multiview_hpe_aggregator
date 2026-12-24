"""Hides some joints from every camera, to test what each method says of what nobody sees.

    python bench/paper/occlude.py <scene> [<scene> ...] [--nets ...]       # <net>_2d.npz -> <net>-occ_2d.npz, and _3d

For HIDDEN seconds out of every PERIOD, the joints of one GROUP (they take turns) disappear for all the people and cameras.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

PERIOD, HIDDEN = 2.5, 1.0
GROUPS = [['left_elbow', 'left_wrist'], ['right_knee', 'right_ankle'], ['right_elbow', 'right_wrist'], ['left_knee', 'left_ankle'],
          ['left_wrist', 'right_wrist'], ['left_knee', 'left_ankle', 'right_knee', 'right_ankle']]


def hidden(scene):
    """T x 17: joints hidden at each tick"""
    t = (scene.t - scene.t[0]) / 1000
    k, out = (t // PERIOD).astype(int), np.zeros((len(t), 17), bool)
    for i in np.flatnonzero(t % PERIOD >= PERIOD - HIDDEN):
        out[i, [C.COCO.index(j) for j in GROUPS[k[i] % len(GROUPS)]]] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--nets', nargs='+', default=['vitpose', 'multihmr'])
    a = ap.parse_args()
    for name in a.scenes:
        scene = C.Scene(name)
        gone = hidden(scene)
        for net in a.nets:
            for kind in ('2d', '3d'):
                path = os.path.join(scene.root, '%s_%s.npz' % (net, kind))
                if os.path.exists(path):
                    d = np.load(path)
                    kp = d['kp'].copy()
                    kp[gone[d['tick']]] = [np.nan, np.nan, 0 if kind == '2d' else np.nan]
                    C.write_detections(name, net + '-occ', kind, d['tick'], d['cam'], d['score'], kp)
        print(name, '%.1f%% of the 12 joints hidden' % (100 * gone[:, 5:].mean()))


if __name__ == '__main__':
    main()
