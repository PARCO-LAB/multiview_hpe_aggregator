"""Shelf bench (Belagiannis et al., CVPR 2014): several people, RGB cameras only, hand-annotated 3D joints.

    ~/collaborice_ws/.venv/bin/python bench/make_shelf.py shelf [--model multiHMR_672_S]      # GPU, ~8 min

- shelf: 5 cameras 1032x776, indoors, up to 4 people around a shelf with strong occlusions. Frames 290-600 (the usual
  test range) and 2350-3199.

The sister dataset Campus was tried and dropped: on its 360x288 images Multi-HMR puts people 0.4-1.5 m too far, so it
would measure the estimator and not the fusion.

Input of the aggregator: Multi-HMR (one RGB image -> SMPL-X in the camera frame), run on each camera on its own. So
the joints are those of a body model, also where the person is hidden, and the depth is guessed from one image.
Multi-HMR and SMPL-X are licensed for research only: never commit the recordings.
The ground truth has 12 limb joints (no neck: its two head points are other landmarks) and does not annotate every
visible person in every frame: det_precision and MOTA of eval_multi.py are not meaningful here.
Timestamps: 25 fps; the frames skipped between the two ranges become a 2 s pause, with new person ids.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.linalg import rq

from benchfmt import PARTS, person, write_bench

DATA = os.path.expanduser('~/nas/dataset')
HSE = os.path.expanduser('~/collaborice_ws/src/human_smplx_estimator')
SETS = {'shelf': ('Shelf', 5, [(290, 600), (2350, 3199)])}
GT = ['right_ankle', 'right_knee', 'right_hip', 'left_hip', 'left_knee', 'left_ankle', 'right_wrist', 'right_elbow',
      'right_shoulder', 'left_shoulder', 'left_elbow', 'left_wrist']
FPS = 25.0

ap = argparse.ArgumentParser()
ap.add_argument('bench', choices=sorted(SETS))
ap.add_argument('--model', default='multiHMR_672_S')
ap.add_argument('--det-thresh', type=float, default=0.3)
args = ap.parse_args()
folder, n_cams, ranges = SETS[args.bench]
root = os.path.join(DATA, folder)


def calibration(c):
    """3x4 projection matrix (world in metres, Z up) -> E camera->world, K."""
    path = '%s/Calibration/Camera%d.cal' % (root, c)
    P = np.array([l.split() for l in open(path).read().split('\n') if l.strip()][:3], float)
    K, R = rq(P[:, :3])
    s = np.diag(np.sign(np.diag(K)))
    K, R = K @ s, s @ R
    t = np.linalg.solve(K, P[:, 3])
    if np.linalg.det(R) < 0:
        R, t = -R, -t
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R.T, -R.T @ t
    return E, K / K[2, 2]


sys.path.insert(0, HSE)
cwd = os.getcwd()
from human_smplx_estimator.multihmr_wrapper import MultiHMRRunner  # noqa: E402
from smplx.joint_names import JOINT_NAMES  # noqa: E402
runner = MultiHMRRunner(args.model)
os.chdir(cwd)
index = {p: JOINT_NAMES.index(p) for p in PARTS[:16]}

frames, times, seg = [], [], []
t0 = 100000.0
for k, (a, b) in enumerate(ranges):
    frames += range(a, b + 1)
    times += [t0 + (f - a) * 1000 / FPS for f in range(a, b + 1)]
    seg += [k] * (b + 1 - a)
    t0 = times[-1] + 2000

cams = {}
for c in range(n_cams):
    E, K = calibration(c)
    d = '%s/Camera%d' % (root, c)
    names = sorted(f for f in os.listdir(d) if f.endswith('.png') and not f.startswith('.'))
    out, start = [], time.time()
    with ThreadPoolExecutor(8) as pool:
        for lo in range(0, len(frames), 64):                     # read ahead without filling the memory
            block = range(lo, min(lo + 64, len(frames)))
            for i, img in zip(block, pool.map(lambda i: cv2.imread(os.path.join(d, names[frames[i]])), block)):
                people = [person({p: E[:3, :3] @ h['j3d'][j] + E[:3, 3] for p, j in index.items()})
                          for h in runner.infer(img, K, det_thresh=args.det_thresh)]
                out.append((times[i], frames[i], people))
    cams['s%d' % c] = {'E': E, 'K': K, 'size': img.shape[1::-1], 'fps': FPS, 'frames': out}
    print('camera %d: centre %s, %d frames, %.2f people per frame, %.0f s' % (
        c, np.round(E[:3, 3], 2), len(out), np.mean([len(p) for _, _, p in out]), time.time() - start), flush=True)

actors = loadmat(os.path.join(root, 'actorsGT.mat'), squeeze_me=True)['actor3D']
gt = []
for t, f, k in zip(times, frames, seg):
    ppl = {}
    for a, track in enumerate(actors):
        if np.size(track[f]) > 3:
            ppl[10 * k + a] = person(dict(zip(GT, np.asarray(track[f], float)[:12])))
    gt.append((t, ppl))
write_bench(args.bench, cams, gt, args.model)
