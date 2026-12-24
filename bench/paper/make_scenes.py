"""Scenes of the comparison: cameras, ticks and ground truth (no detections: detect.py makes them from frames.json).

    ~/collaborice_ws/.venv/bin/python bench/paper/make_scenes.py panoptic|panoptic2|shelf|dev|panoptic3|campus

- panoptic (test): office1 and office2 (one person); haggling and ultimatum1 on minutes that were never used to choose any
  parameter of COMETH, seen by all the 10 Kinects (5 of them never used either); office2 also by the 31 HD cameras.
- panoptic2 (test of the second version): tools1, one or two people, never used before.
- shelf: the frames of bench/shelf (290-600, the usual test range, and 2350-3199).
- dev: the scenes on which the parameters of mapIK were chosen, from the recordings already made (yolo26s, vitpose).
- panoptic3 (blind test, opened after every method was frozen): haggling2 (170407_haggling_a1, 11391-13190, 3 people
  with IDs never seen in the other haggling scenes, Kinects 1-10) and ultimatum2 (160422_ultimatum1, 21600-23399, 7
  people, Kinects 1-10). Not built: 160906_band4. Its Kinect videos have no synctables on the NAS, and the band stands
  still (about 1.2 px of motion per frame): no window of the video reachable from its ground truth fixes the lag of a
  camera to one frame (the 2D match is flat over 80 frames of lag).
- campus (test, Campus Seq1, 3 RGB cameras, 2D only): every annotated frame, so the protocol's 350-470 and 650-750
  (one-based) are inside. Its 3D annotation reprojects onto the 2D one (checked before use).

frames.json: {"kind", "source": [per camera], "frame": [T x C, -1 = missing]}. Ticks at 15 Hz (25 on Shelf). The Kinects are
not synchronised: each tick takes the frame closest in time (up to 17 ms away).
"""
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.expanduser('~/mqtt_maeve_cpp/tool'), os.path.expanduser('~/mqtt_maeve_cpp')]
import common as C  # noqa: E402

NAS = os.path.expanduser('~/nas/dataset')
BENCH = os.path.dirname(HERE)
PARTS = ['nose', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist',
         'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']   # old format
TO12 = [PARTS.index(j) for j in C.JOINTS]
TEST = {'panoptic_office1': ('170915_office1', 3452, 5252), 'panoptic_office2': ('170407_office2', 2050, 3850),
        'panoptic_haggling': ('170407_haggling_a1', 8000, 9800), 'panoptic_ultimatum': ('160422_ultimatum1', 12000, 13800)}
# Opened after the second version of mapIK was chosen on the dev scenes: it had to have a test of its own. The images and the
# videos of its Kinects 7-10 are damaged or missing on the NAS
TEST2 = {'panoptic_tools': ('161029_tools1', 3500, 5300)}
DEV = {'dev_haggling': 'panoptic', 'dev_ultimatum': 'panoptic_160422_ultimatum1', 'dev_sports': 'panoptic_161029_sports1',
       'dev_build': 'panoptic_161029_build1'}
TEST3 = {'panoptic_haggling2': ('170407_haggling_a1', 11391, 13190), 'panoptic_ultimatum2': ('160422_ultimatum1', 21600, 23399)}
CAMPUS = os.path.join(NAS, 'CampusSeq1')
CAMPUS_JOINTS = dict(zip(['right_ankle', 'right_knee', 'right_hip', 'left_hip', 'left_knee', 'left_ankle', 'right_wrist',
                          'right_elbow', 'right_shoulder', 'left_shoulder', 'left_elbow', 'left_wrist'], range(12)))  # ReadMe order


def frames_json(name, **k):
    json.dump(k, open(os.path.join(C.DATA, name, 'frames.json'), 'w'))


def at_ticks(times, people, ticks):
    """[{id: 12 x 3}] at times -> T x P x 12 x 3 at the ticks, interpolated, NaN where one of the two frames is missing."""
    ids = sorted({i for p in people for i in p})
    a = np.full((len(times), len(ids), 12, 3), np.nan)
    for k, p in enumerate(people):
        for i, x in p.items():
            a[k, ids.index(i)] = x
    x = np.interp(ticks, times, np.arange(len(times)))
    i = np.minimum(x.astype(int), len(times) - 2)
    w = (x - i)[:, None, None, None]
    return np.where(w == 0, a[i], a[i] * (1 - w) + a[i + 1] * w)


def joints12(keypoints):
    return np.array([keypoints[i] if len(keypoints[i]) == 3 and keypoints[i][0] is not None else [np.nan] * 3 for i in TO12], float)


def nearest(times, ticks, limit):
    i = np.clip(np.searchsorted(times, ticks), 1, len(times) - 1)
    i -= ticks - times[i - 1] < times[i] - ticks
    return np.where(np.abs(times[i] - ticks) <= limit, i, -1)


def panoptic(name, sequence, a, b, hd=False, nodes=range(1, 11)):
    from concurrent.futures import ThreadPoolExecutor
    from panoptic import PAN2BENCH, PanopticKinectSource, Sequence
    root = '%s/panoptic-toolbox/%s' % (NAS, sequence)
    seq = Sequence(root)
    with ThreadPoolExecutor(16) as pool:
        g = [x for x in pool.map(seq.ground_truth, range(a, b + 1)) if x]
    times = np.array([x['timestamp'] for x in g])
    people = [{p['id']: joints12(p['keypoints']) for p in x['people']} for x in g]
    if hd:
        cal = [c for c in json.load(open('%s/calibration_%s.json' % (root, sequence)))['cameras'] if c['type'] == 'hd']
        cal = [c for c in cal if os.path.exists('%s/hdVideos/hd_%s.mp4' % (root, c['name']))]
        E = []
        for c in cal:
            R, t = np.array(c['R']), np.array(c['t']).reshape(3)
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = R.T, -R.T @ t
            M = PAN2BENCH @ M                       # camera (cm) -> world (m): the scale goes to the translation only
            M[:3, :3] *= 100
            E.append(M)
        ticks, every = times[::2], [x['hd'] for x in g][::2]
        C.write_scene(name, 'panoptic', ['h' + c['name'][3:] for c in cal], [c['K'] for c in cal], E, [c['resolution'] for c in cal],
                      ticks, np.zeros(len(ticks), int), [sequence], at_ticks(times, people, ticks))
        # The videos start at the HD frame 0
        frames_json(name, kind='video', source=['%s/hdVideos/hd_%s.mp4' % (root, c['name']) for c in cal],
                    frame=[[h] * len(cal) for h in every], dist=[c['distCoef'] for c in cal])
    else:
        ticks = np.arange(times[0], times[-1], 1000 / 15)
        src = [PanopticKinectSource(root, n, (a - 5, b + 5)) for n in nodes]
        frame = np.stack([nearest(np.array([t for _, t in s.frames]), ticks, 25) for s in src], 1)
        frame = np.where(frame >= 0, np.stack([np.array([i for i, _ in s.frames])[frame[:, k]] for k, s in enumerate(src)], 1), -1)
        C.write_scene(name, 'panoptic', ['k%d' % s.node for s in src], [s.K for s in src], [seq.extrinsics(s.node) for s in src],
                      [(1920, 1080)] * len(src), ticks, np.zeros(len(ticks), int), [sequence], at_ticks(times, people, ticks))
        frames_json(name, kind='kinect', source=[[root, s.node] for s in src], frame=frame.tolist(),
                    dist=[np.ravel(s.s['distCoeffs_color'])[:5].tolist() for s in src])
    print(name, len(ticks), 'ticks, people per tick', np.isfinite(at_ticks(times, people, ticks)[..., 0]).any(-1).sum(1).mean(), flush=True)


def from_bench(name, bench, dataset, rate, nets):
    """A scene out of an existing bench and of its recordings."""
    folder = os.path.join(BENCH, bench, 'data')
    cams = open(os.path.join(BENCH, bench, 'cfg', 'cameras')).read().split()
    meta = [json.load(open('%s/%s_meta.json' % (folder, c))) for c in cams]
    g = json.load(gzip.open(folder + '/gt.json.gz', 'rt'))
    times = np.array([x['timestamp'] for x in g])
    people = [{p['id']: joints12(p['keypoints']) for p in x['people']} for x in g]
    ticks = times if rate is None else np.arange(times[0], times[-1], 1000 / rate)
    gaps = np.flatnonzero(np.diff(ticks) > 1500) + 1
    segment = np.searchsorted(gaps, np.arange(len(ticks)), side='right')
    E = [np.array(m['extrinsics'], float) for m in meta]
    for e in E:                                      # rounded to 5 digits in the meta files
        u, _, vt = np.linalg.svd(e[:3, :3])
        e[:3, :3] = u @ vt
    C.write_scene(name, dataset, cams, [m['camera']['K'] for m in meta], E, [m['camera']['resolution'].split('x') for m in meta], ticks,
                  segment, ['%s_%d' % (bench, k) for k in range(len(gaps) + 1)], at_ticks(times, people, ticks))
    coco = [C.COCO.index(p) for p in PARTS]
    for net, out in nets.items():
        for kind, pattern in (('2d', '%s/%s_%s_2d.json.gz'), ('3d', '%s/%s_%s.json.gz')):
            rows, paths = [], [pattern % (folder, c, net) for c in cams]
            if not all(map(os.path.exists, paths)):
                continue
            for k, path in enumerate(paths):
                r = json.load(gzip.open(path, 'rt'))
                for tick, i in enumerate(nearest(np.array([m['timestamp'] for m in r], float), ticks, 40)):
                    for p in (r[i]['people2d'] if kind == '2d' else r[i]['continuousState']) if i >= 0 else []:
                        q, kp = p['keypoints'] if kind == '2d' else p, np.full((17, 3), np.nan)
                        for j, x in zip(coco, q):
                            if len(x) >= 3 and x[0] is not None:
                                kp[j] = x[:3]
                        if kind == '2d':
                            kp[np.isnan(kp[:, 0]), 2] = 0
                        rows.append((tick, k, p.get('score', 1.) if kind == '2d' else 1., kp))
            C.write_detections(name, out, kind, *zip(*rows))
    print(name, len(ticks), 'ticks', len(gaps) + 1, 'segments', C.Scene(name).nets('2d'), C.Scene(name).nets('3d'), flush=True)


def campus(name='campus'):
    """Campus Seq1 (Belagiannis et al.): 3 RGB cameras, 25 fps, 2D only. Every annotated frame is kept, so the usual
    protocol's 350-470 and 650-750 (one-based) are among them. Checked on all the annotated frames: the 3D annotation,
    projected with P0..P2, lies within 1 px (median) of the 2D annotation of cameras 0 and 1 (and exactly on camera 2)."""
    import scipy.io as sio
    from scipy.linalg import rq
    a3 = sio.loadmat(os.path.join(CAMPUS, 'actorsGT.mat'), squeeze_me=False)['actor3D'][0]
    F, order = a3[0].shape[0], [CAMPUS_JOINTS[j] for j in C.JOINTS]
    pose = np.full((F, 3, 12, 3), np.nan)                 # metres, z up (the head is 1.9 m above the ankles)
    for p in range(3):
        for f in range(F):
            if a3[p][f, 0].size:
                pose[f, p] = np.asarray(a3[p][f, 0], float)[order]
    annotated = np.flatnonzero((np.isfinite(pose).all(-1).sum(-1) >= 6).any(1))
    runs = np.split(annotated, np.flatnonzero(np.diff(annotated) > 25) + 1)   # a gap of more than 1 s: a new segment
    t, seg, gt, frame = [], [], [], []
    for k, run in enumerate(runs):
        times = np.arange(run[0], run[-1] + 1) * 40.0      # ms at 25 fps
        people = [{p: pose[f, p] for p in range(3)} for f in range(run[0], run[-1] + 1)]
        ticks = np.arange(times[0], times[-1], 1000 / 15)
        t.append(ticks)
        seg.append(np.full(len(ticks), k))
        gt.append(at_ticks(times, people, ticks))
        frame.append(np.round(ticks / 40.0).astype(int))
    K, E, names = [], [], []
    for c in range(3):
        P = np.loadtxt(os.path.join(CAMPUS, 'Calibration', 'P%d.txt' % c))
        k, r = rq(P[:, :3])
        d = np.diag(np.sign(np.diag(k)))
        k, r = k @ d, d @ r                                 # positive focal lengths: P[:, :3] = k r
        k = k / k[2, 2]
        m = np.linalg.solve(k, P[:, :3])                    # = s R, R a rotation
        s = np.linalg.norm(m[0])
        R, tv = m / s, np.linalg.solve(k, P[:, 3]) / s
        assert np.linalg.det(R) > 0
        e = np.eye(4)
        e[:3, :3], e[:3, 3] = R.T, -R.T @ tv
        K.append(k)
        E.append(e)
        files = sorted(f for f in os.listdir(os.path.join(CAMPUS, 'Camera%d' % c)) if f.endswith('.png') and not f.startswith('.'))
        assert files == ['campus4-c%d-%05d.png' % (c, f) for f in range(F)]
        names.append(files)
    t, seg, gt = np.concatenate(t), np.concatenate(seg), np.concatenate(gt)
    frame = np.repeat(np.concatenate(frame)[:, None], 3, axis=1)
    C.write_scene(name, 'campus', ['cam%d' % c for c in range(3)], K, E, [[360, 288]] * 3, t, seg,
                  ['campus_%d' % k for k in range(len(runs))], gt)
    frames_json(name, kind='images', source=[os.path.join(CAMPUS, 'Camera%d' % c) for c in range(3)], frame=frame.tolist(),
                names=names, dist=[None] * 3)
    print(name, len(t), 'ticks in', len(runs), 'segments', frame.shape, flush=True)


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'panoptic':
        for n, v in TEST.items():
            panoptic(n, *v)
        panoptic('panoptic_office2_hd', *TEST['panoptic_office2'], hd=True)
    if what == 'panoptic2':
        for n, v in TEST2.items():
            panoptic(n, *v, nodes=range(1, 7))
    if what == 'shelf':
        from_bench('shelf', 'shelf', 'shelf', None, {'new': 'multihmr'})
        d = [sorted(f for f in os.listdir('%s/Shelf/Camera%d' % (NAS, c)) if f.endswith('.png') and not f.startswith('.')) for c in range(5)]
        ids = [m['frame_id'] for m in json.load(gzip.open(BENCH + '/shelf/data/s0_new.json.gz', 'rt'))]
        frames_json('shelf', kind='images', source=['%s/Shelf/Camera%d' % (NAS, c) for c in range(5)], frame=[[i] * 5 for i in ids],
                    names=d, dist=[None] * 5)
    if what == 'dev':
        for n, b in DEV.items():
            from_bench(n, b, 'panoptic', 15, {'yolo26s': 'yolo26s', 'vitpose': 'vitpose', 'multihmr': 'multihmr', 'new': 'rtmpose'})
    if what == 'panoptic3':
        for n, v in TEST3.items():
            panoptic(n, *v)
    if what == 'campus':
        campus()
