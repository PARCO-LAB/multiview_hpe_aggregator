"""2D recordings of the benches: what a calibrated RGB camera with a 2D pose network gives, without any depth.

    C=~/.cache/bench_estimators                       # packages and weights, see make_estimators.py
    PYTHONPATH=$C/site ~/collaborice_ws/.venv/bin/python bench/make_points2d.py panoptic [--nets yolo26s vitpose] [--cams k6]
    PYTHONPATH=$C/site ~/collaborice_ws/.venv/bin/python bench/make_points2d.py shelf        # vicon, panoptic_<sequence>
    ~/collaborice_ws/.venv/bin/python bench/make_points2d.py h36m_s9                         # CPN points of the lab (NAS), no GPU

Same frames, networks and thresholds as the 3D recordings (make_estimators.py, make_h36m.py, make_shelf.py), so the two
kinds of input can be compared. Output: data/<cam>_<net>_2d.json.gz, a list of
{"timestamp" (ms), "frame_id", "people2d": [{"score", "keypoints": 18 x [u, v, confidence] or []}]}, points in the order of
util/constant.py: Joints, without the two middle points. Pixels are corrected for the lens distortion: they follow the pinhole
model with the K of <cam>_meta.json. People without hips are kept (the 3D recordings drop them).
"""
import argparse
import collections
import concurrent.futures
import csv
import gzip
import json
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NAS = os.path.expanduser('~/nas')
SHELF = [(290, 600), (2350, 3199)]                    # as make_shelf.py
COCO = ['nose', None, None, 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
PARTS = [p for p in COCO if p] + ['neck', 'mid_shoulders', 'mid_hips']
THRESH = {'yolo26s': 0.5, 'vitpose': 0.3}
Image = collections.namedtuple('Image', 'bgr timestamp frame_id')


def meta(bench, cam):
    return json.load(open(os.path.join(HERE, bench, 'data', cam + '_meta.json')))


def undistort(uv, K, dist):
    """Pixels -> pixels of the pinhole camera with the same K."""
    if dist is None or not len(uv):
        return uv
    return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), K, np.asarray(dist, float), P=K).reshape(-1, 2)


def message(timestamp, frame_id, people):
    """people: [(score, {part: (u, v, confidence)})]"""
    return {'timestamp': float(timestamp), 'frame_id': int(frame_id), 'people2d': [
        {'score': round(float(s), 3), 'keypoints': [
            [round(float(p[n][0]), 2), round(float(p[n][1]), 2), round(float(p[n][2]), 3)] if n in p else [] for n in PARTS]}
        for s, p in people]}


def write(bench, cam, net, messages):
    path = os.path.join(HERE, bench, 'data', '%s_%s_2d.json.gz' % (cam, net))
    with gzip.open(path, 'wt') as f:
        json.dump(messages, f, separators=(',', ':'))
    print('%s %s %s: %d frames, %.2f people per frame' % (bench, cam, net, len(messages), np.mean([len(m['people2d']) for m in messages])),
          flush=True)


def images(bench, cam):
    """-> [(path, timestamp ms, frame id)], distortion of the lens or None"""
    if bench == 'shelf':
        folder = '%s/dataset/Shelf/Camera%s' % (NAS, cam[1:])
        names = sorted(f for f in os.listdir(folder) if f.endswith('.png') and not f.startswith('.'))
        times = {m['frame_id']: m['timestamp'] for m in json.load(gzip.open(os.path.join(HERE, bench, 'data', cam + '_new.json.gz'), 'rt'))}
        return [(os.path.join(folder, names[i]), times[i], i) for a, b in SHELF for i in range(a, b + 1)], None
    sys.path[:0] = [os.path.expanduser('~/mqtt_maeve_cpp'), os.path.expanduser('~/mqtt_maeve_cpp/tool')]
    if bench == 'vicon':
        from bevibe_edge.sources.folder import read_index
        folder = '%s/BEFINE/validation_04_02_2022/images/%s' % (NAS, cam)       # rectified by the ZED SDK
        return [('%s/color/%d.png' % (folder, i), t / 1e6, i) for i, t in read_index(folder + '/index.csv')], None
    from panoptic import PanopticKinectSource
    title = open(os.path.join(HERE, bench, 'data', 'README.md')).readline()       # sequence and HD range of the bench
    seq, a, b = re.search(r'`(\w+)`, HD frames (\d+)-(\d+)', title).groups()
    src = PanopticKinectSource('%s/dataset/panoptic-toolbox/%s' % (NAS, seq), int(cam[1:]), (int(a), int(b)))
    folder = os.path.join(src.seq.root, 'kinectImgs', '50_%02d' % src.node)
    return [('%s/50_%02d_%08d.jpg' % (folder, src.node, i + 1), t, i) for i, t in src.frames], np.ravel(src.s['distCoeffs_color'])[:5]


def detect(bench, cams, names, limit):
    sys.path.insert(0, HERE)
    import make_estimators as E

    raw = lambda kp, conf, scores, frame, thresh: [(s, k, c) for s, k, c in zip(scores, kp, conf)]   # noqa: E731
    E.lifted = raw                                                                # the networks return their pixels
    yolo = E.Yolo()
    nets = {n: yolo if n == 'yolo26s' else E.VitPose(yolo) for n in names}
    for cam in cams:
        K = np.array(meta(bench, cam)['camera']['K'])
        frames, dist = images(bench, cam)
        frames, start = frames[:limit], time.time()
        out = {n: [] for n in nets}
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            for lo in range(0, len(frames), 64):                                  # read ahead without filling the memory
                block = frames[lo:lo + 64]
                for (path, t, i), bgr in zip(block, pool.map(cv2.imread, [p for p, _, _ in block])):
                    if bgr is None:
                        continue
                    image = Image(bgr, t, i)
                    for n, net in nets.items():
                        people = []
                        for score, kp, conf in net(image):
                            uv = undistort(kp, K, dist)
                            people.append((score, {p: (*uv[j], conf[j]) for j, p in enumerate(COCO) if p and conf[j] >= THRESH[n]}))
                        out[n].append(message(t, i, people))
        for n, m in out.items():
            write(bench, cam, n + ('-test' if limit else ''), m)
        print('  %.0f s' % (time.time() - start), flush=True)


def h36m(bench, cams):
    """CPN points of the lab at the instants of the 3D recording. The K of make_h36m.py already fits the pixels to 1 px (median)."""
    subject = bench.split('_')[1].upper()
    takes = {'S9': ['Walking', 'Sitting', 'Phoning', 'Smoking'], 'S11': ['Walking', 'Purchases', 'Photo', 'WalkDog']}[subject]
    parts = {side + limb: s + limb.capitalize() for s, side in (('L', 'left_'), ('R', 'right_'))
             for limb in ('shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')}
    parts['nose'] = 'Nose'
    for index, cam in enumerate(cams):
        recording = json.load(gzip.open(os.path.join(HERE, bench, 'data', cam + '_new.json.gz'), 'rt'))
        out = []
        for k, take in enumerate(takes):
            part = recording[k * len(recording) // len(takes):(k + 1) * len(recording) // len(takes)]
            with open('%s/HUMAN_MODEL/dataset/csv_CPN/2D/%d/%s_%s.csv' % (NAS, index, subject, take)) as f:
                rows = list(csv.reader(f))
            names = [c.rsplit(':', 1)[0] for c in rows[0]]
            a = np.array(rows[1:], float)
            for m in part:
                r = a[m['frame_id']]
                p = {q: r[names.index(c):names.index(c) + 3] for q, c in parts.items()}
                out.append(message(m['timestamp'], m['frame_id'], [(1, {q: (*v[:2], v[2] / 100) for q, v in p.items()})]))
        write(bench, cam, 'cpn', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bench')
    ap.add_argument('--nets', nargs='+', default=['yolo26s', 'vitpose'], choices=list(THRESH))
    ap.add_argument('--cams', nargs='+')
    ap.add_argument('--limit', type=int, help='first frames only, written as <cam>_<net>-test_2d')
    args = ap.parse_args()
    cams = args.cams or open(os.path.join(HERE, args.bench, 'cfg', 'cameras')).read().split()
    if args.bench.startswith('h36m'):
        h36m(args.bench, cams)
    else:
        detect(args.bench, cams, args.nets, args.limit)
