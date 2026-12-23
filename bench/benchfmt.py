"""Shared writer for the benches built from public datasets (make_h36m.py, make_shelf.py): same files and formats as
bench/panoptic, so that run.sh, panoptic_all.sh (BENCHES=...), sweep.py and eval_multi.py work on them unchanged."""
import gzip
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# util/constant.py: Joints
PARTS = ['nose', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
         'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle',
         'right_ankle', 'neck', 'mid_shoulders', 'mid_hips']


def person(points):
    """{part: xyz} -> 18 x [x, y, z] ([] = not measured), with the mid points."""
    pts = {k: np.asarray(v, float) for k, v in points.items() if v is not None and np.isfinite(v).all()}
    for mid, side in (('mid_shoulders', 'shoulder'), ('mid_hips', 'hip')):
        if 'left_' + side in pts and 'right_' + side in pts:
            pts[mid] = (pts['left_' + side] + pts['right_' + side]) / 2
    return [np.round(pts[p], 5).tolist() if p in pts else [] for p in PARTS]


def _gz(path, obj):
    with gzip.open(path, 'wt') as f:
        json.dump(obj, f, separators=(',', ':'))


def write_bench(name, cams, gt, model):
    """cams: {camera: {'E': 4x4 camera->world (m, Z up), 'K': 3x3, 'size': (w, h), 'fps': float,
    'frames': [(timestamp ms, frame id, [person, ...])]}}; gt: [(timestamp ms, {id: person})]."""
    root = os.path.join(HERE, name)
    os.makedirs(os.path.join(root, 'cfg'), exist_ok=True)
    os.makedirs(os.path.join(root, 'data'), exist_ok=True)
    for cam, c in cams.items():
        _gz(os.path.join(root, 'data', cam + '_new.json.gz'),
            [{'continuousState': p, 'frame_id': int(i), 'timestamp': float(t), 'timestamp_pub': float(t)}
             for t, i, p in c['frames']])
        meta = {'version': 1, 'node': cam, 'frame': 'world', 'extrinsics': np.round(c['E'], 5).tolist(), 'units': 'm',
                'backend': 'recorded', 'model': model,
                'camera': {'type': name, 'source': name + '/' + cam, 'resolution': '%dx%d' % tuple(c['size']),
                           'fps': c['fps'], 'K': np.asarray(c['K'], float).tolist()}}
        json.dump(meta, open(os.path.join(root, 'data', cam + '_meta.json'), 'w'))
        np.savetxt(os.path.join(root, 'cfg', 'E_%s.txt' % cam), c['E'], fmt='%.6f', delimiter=',')
        np.savetxt(os.path.join(root, 'cfg', 'K_%s.txt' % cam), c['K'], fmt='%.6f', delimiter=',')
    _gz(os.path.join(root, 'data', 'gt.json.gz'),
        [{'timestamp': float(t), 'people': [{'id': int(i), 'keypoints': p} for i, p in ppl.items()]} for t, ppl in gt])
    open(os.path.join(root, 'cfg', 'cameras'), 'w').write('\n'.join(cams) + '\n')
    ini = open(os.path.join(HERE, 'panoptic', 'cfg', 'aggregator.ini')).read().splitlines()
    topic = 'topic=' + json.dumps(['befine/' + c for c in cams], separators=(',', ':'))
    ini = [topic if l.startswith('topic=[') else l for l in ini]
    open(os.path.join(root, 'cfg', 'aggregator.ini'), 'w').write('\n'.join(ini) + '\n')
