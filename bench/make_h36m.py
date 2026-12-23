"""Human3.6M benches h36m_s9 and h36m_s11: 4 RGB cameras (no depth sensor), one person, Vicon ground truth.

Input of the aggregator: monocular 3D poses computed camera by camera (CPN 2D keypoints lifted by Ray3D, absolute
position in the world), 2024 outputs of the lab on the NAS, HUMAN_MODEL/dataset/csv_CPN/3D_Ray3D_4. The csv_openpose and
csv_trtpose 3D_FCN folders are NOT usable: their pelvis is the Vicon one (0.0 cm of error in every camera).
S9 and S11 are the usual test subjects. One bench per subject because the cameras moved between subjects.

Each bench is a series of 10 s excerpts (seconds 5-15) of different actions, 2 s apart; every excerpt has its own
person id. S9 Greeting, SittingDown and Waiting and S11 Directions are left out: known problems in the dataset.
The calibration comes from the dataset itself: rigid fit between the world and the camera-frame Vicon poses for E,
least squares on the projected poses for K (distortion ignored). Needs cdflib, which is not in the project .venv:

    uv run --no-project --python 3.10 --with numpy==1.26.4 --with cdflib bench/make_h36m.py
"""
import csv
import os

import cdflib
import numpy as np

from benchfmt import person, write_bench

NAS = os.path.expanduser('~/nas')
CSV = NAS + '/HUMAN_MODEL/dataset'
RAW = NAS + '/dataset/HUMAN3.6M'
SRC = 'csv_CPN/3D_Ray3D_4'
CAMS = ['54138969', '55011271', '58860488', '60457274']
TAKES = {'S9': ['Walking', 'Sitting', 'Phoning', 'Smoking'], 'S11': ['Walking', 'Purchases', 'Photo', 'WalkDog']}
FPS, STEP, START, LENGTH, GAP = 50, 2, 5, 10, 2     # STEP 2: 25 Hz
SIDES = {'L': 'left_', 'R': 'right_'}
LIMBS = ['Shoulder', 'Elbow', 'Wrist', 'Hip', 'Knee', 'Ankle']


def read(path):
    """CSV with columns <Joint>:X, :Y, :Z -> {part: (frames, 3)}, metres, Z up."""
    with open(path) as f:
        r = csv.reader(f)
        names = [c.split(':')[0] for c in next(r)]
        a = np.array([[float(x) if x else np.nan for x in row] for row in r])
    return {side + limb.lower(): a[:, names.index(s + limb):names.index(s + limb) + 3]
            for s, side in SIDES.items() for limb in LIMBS}


def pose(kind, subject, name):
    p = '%s/%s/MyPoseFeatures/%s/%s.cdf' % (RAW, subject, kind, name)
    a = np.asarray(cdflib.CDF(p).varget('Pose'))
    return a.reshape(a.shape[-2], 32, -1).astype(float)


def calibration(subject, cam, action='Walking'):
    world = pose('D3_Positions', subject, action) / 1000
    local = pose('D3_Positions_mono', subject, action + '.' + cam) / 1000
    pix = pose('D2_Positions', subject, action + '.' + cam)
    n = min(len(world), len(local), len(pix))
    w, c, uv = (x[:n:5].reshape(-1, x.shape[-1]) for x in (world, local, pix))
    mw, mc = w.mean(0), c.mean(0)
    u, _, vt = np.linalg.svd((c - mc).T @ (w - mw))
    R = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T          # camera -> world
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R, mw - R @ mc
    res = np.linalg.norm(c @ R.T + E[:3, 3] - w, axis=1).max()
    K = np.eye(3)
    for i in range(2):
        (K[i, i], K[i, 2]), *_ = np.linalg.lstsq(np.c_[c[:, i] / c[:, 2], np.ones(len(c))], uv[:, i], rcond=None)
    rep = np.median(np.linalg.norm((c / c[:, 2:]) @ K[:2].T - uv, axis=1))
    print('%s %s: E residual %.2f mm, reprojection %.1f px, centre %s' % (subject, cam, res * 1000, rep,
                                                                         np.round(E[:3, 3], 2)))
    assert res < 2e-3 and rep < 10
    return E, K


for subject, takes in TAKES.items():
    cams = {}
    for c in CAMS:
        E, K = calibration(subject, c)
        cams['c' + c] = {'E': E, 'K': K, 'size': (1000, 1000), 'fps': FPS / STEP, 'frames': []}
    gt = []
    for k, take in enumerate(takes):
        g = read('%s/csv_clean/%s_%s.csv' % (CSV, subject, take))
        n = len(g['left_hip'])
        rows = range(START * FPS, (START + LENGTH) * FPS)
        t0 = 100000 + k * (LENGTH + GAP) * 1000
        times = [t0 + (i - rows[0]) * 1000 / FPS for i in rows]
        gt += [(t, {k: person({p: v[i] for p, v in g.items()})}) for t, i in zip(times, rows)]
        for c in CAMS:
            a = read('%s/%s/%s/%s_%s.csv' % (CSV, SRC, c, subject, take))
            m = len(a['left_hip'])
            assert abs(m - n) <= 2, (subject, take, c, m, n)
            cams['c' + c]['frames'] += [(t, i, [person({p: v[i] for p, v in a.items()})])
                                        for t, i in list(zip(times, rows))[::STEP]]
    write_bench('h36m_' + subject.lower(), cams, gt, 'cpn+ray3d')
