"""MVPose (Dong, Jiang, Huang, Bao, Zhou, CVPR 2019; T-PAMI 2021): multi-person 3D pose from multiple views, on our 2D snapshots.

Source: github.com/zju3dv/mvpose, commit 38b958f ("add tpami"), cloned to ~/.cache/paper/mvpose (MVPOSE_DIR overrides it).
Licence: Apache 2.0 (its LICENSE file); its README carries a SenseTime copyright notice. Nothing of the clone is committed.
Environment: ~/.cache/paper/mvpose/.venv, Python 3.8, torch 1.13.1+cpu, numpy 1.23.5, scipy 1.10.1, opencv-python-headless
4.8.1.78, Cython 0.29.37 (the clone's src/m_lib/pictorial.pyx built with `CFLAGS=-I<numpy include> setup.py build_ext --inplace`).

    ~/.cache/paper/mvpose/.venv/bin/python bench/paper/methods/mvpose.py <scene> --net yolo26s --kind 2d [--cameras k6+k8] [--max-ticks N]

VARIANT (declared): GEOMETRY ONLY, TOP-DOWN. The authors' default is metric='geometry mean' (geometry x re-identification
features of CamStyle) and hybrid=True (3D pictorial structure over the heatmaps). Our snapshots have no images and no
heatmaps, so neither can be computed: the affinity is the geometric one alone (their metric 'Geometry only'), and the 3D
comes from their top-down kernel (_top_down_pose_kernel: triangulation of the best pair of views per person).

Taken from the project:
- src/models/matchSVT.py: matchSVT, unchanged (imported from the clone). Its transform_closure is src/m_lib/pictorial.pyx.
- src/models/match_solver.py: imported only because matchSVT imports it (myproj2dpam runs only for dual_stochastic_SVT).
- src/m_utils/geometry.py: check_bone_length, unchanged (imported). projected_distance, geometry_affinity,
  get_min_reprojection_error: copied below, with NaN handling (CHANGED, see below).
- src/models/estimate3d.py: MultiEstimator._estimate3d and _top_down_pose_kernel, copied and reduced to the path used here.
- src/m_utils/mem_dataset.py: the fundamental-matrix formula (fundamental_op, F[i, j] + 1e-12 when zero) and the dimGroup
  construction, copied.

Parameters (the authors' defaults, src/models/model_config.py; nothing chosen on our data):
  alpha_SVT=0.5, lambda_SVT=50, dual_stochastic_SVT=False, use_mincut=False, use_bundle=False, check_bone_length 0.1-0.7 m,
  and the matchSVT defaults (tol 5e-4, maxIter 500, mu 64, pSelect 1). Output: the 17 COCO joints, of which the 12 of
  common.JOINTS (indices 5..16) are kept. id = -1 (MVPose is per frame, no tracking).

CHANGED with respect to the clone (each one is marked CHANGED in the code):
 1. NaN (= joint not seen, confidence 0): substituted by 0 before any cv2 call and excluded from every mean or sum. Epipolar
    distance: mean over the joints seen in both views; pairs with no common joint get 25 px, the authors' value for
    "no evidence" (their distance_matrix initialisation); the two directions of a camera pair are averaged over the finite
    ones. Reprojection error (get_min_reprojection_error): over the joints triangulated and seen in the other view, scaled
    by 17/n (identical to the authors' Frobenius norm when all 17 joints are present). Triangulation: a joint missing in
    either view is NaN in the output.
 2. The spectral initialisation (W.eig, torch 0.4 API) is dropped: its X0 is never passed to matchSVT, so it has no effect.
 3. The appearance term and the hybrid kernel are not run (see VARIANT).
 4. Modern torch: argmax is not implemented for bool, so the row is converted to uint8 before it (same index).
 5. If no group of two or more detections is matched in a tick, that tick gives no poses (their reshape(N, -1) fails on an
    empty selection).
 6. One thread (OMP/MKL/torch set to 1), as in the other benches; no algorithmic change.

The points under the confidence threshold are given to it too (raw=True): it has no notion of a joint not seen, and without
them it loses many joints. NaN then only remains for the networks that do not give a joint at all.

Noticed in the authors' code, NOT changed: transform_closure (src/m_lib/pictorial.pyx, and the Python twin in
src/m_utils/algorithm.py) overwrites temp[i, j] at every k instead of OR-ing over k, so only k = N-1 counts. On the chain
0-1-2 it returns groups {0,1} and {1,2}: the closure is not transitive and a person can sit in two groups.

Ground truth is never read; the only inputs are the snapshots and scene.json (through common.Scene).
"""
import argparse
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):      # CHANGED 6: one thread
    os.environ.setdefault(_v, '1')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                                     # bench/paper, for common
MVPOSE = os.path.expanduser(os.environ.get('MVPOSE_DIR', '~/.cache/paper/mvpose'))
sys.path.insert(0, MVPOSE)

import cv2                                                                    # noqa: E402
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
from common import JOINTS, Scene, save_result                                 # noqa: E402
from src.m_utils.geometry import check_bone_length                            # noqa: E402  (unchanged)
from src.models.matchSVT import matchSVT                                      # noqa: E402  (unchanged)

torch.set_num_threads(1)
METHOD = 'mvpose'
ALPHA_SVT, LAMBDA_SVT, DUAL_STOCHASTIC = 0.5, 50, False                       # src/models/model_config.py
DEFAULT_DIST = 25.                                                            # geometry_affinity initialisation
J = 17                                                                        # COCO joints of MVPose


# ---------- geometry (src/m_utils/geometry.py, NaN-aware: CHANGED 1) ----------
def projected_distance(pts_0, pts_1, F):
    """pts_0: N0 x 17 x 2, pts_1: N1 x 17 x 2 (NaN = not seen) -> N0 x N1: mean over the joints seen in both, NaN if none.
    The distance is the unnormalised |x_1 . (F^T x_0)| of the original (its line normalisation is commented out there)."""
    seen0, seen1 = np.isfinite(pts_0).all(-1), np.isfinite(pts_1).all(-1)                     # CHANGED 1
    p0, p1 = np.where(np.isfinite(pts_0), pts_0, 0.), np.where(np.isfinite(pts_1), pts_1, 0.)
    lines = cv2.computeCorrespondEpilines(p0.reshape(-1, 1, 2), 2, F).reshape(-1, J, 3)     # as the original
    points_1 = np.ones((p1.shape[0], J, 3))
    points_1[..., :2] = p1
    dist = np.abs(np.einsum('ikc,jkc->ijk', lines, points_1))                                # N0 x N1 x 17
    both = seen0[:, None, :] & seen1[None, :, :]                                              # CHANGED 1
    n = both.sum(-1)
    return np.where(n > 0, (dist * both).sum(-1) / np.maximum(n, 1), np.nan)


def geometry_affinity(points_set, Fs, dimGroup):
    """Authors' geometry_affinity: pairwise epipolar distance over the cameras, then a sigmoid of the normalised distance."""
    M = points_set.shape[0]
    distance_matrix = np.ones((M, M), dtype=np.float32) * DEFAULT_DIST
    np.fill_diagonal(distance_matrix, 0)
    C = len(dimGroup) - 1
    for h in range(C):
        for k in range(h + 1, C):
            if dimGroup[h] == dimGroup[h + 1] or dimGroup[k] == dimGroup[k + 1]:
                continue
            pose_id0 = points_set[dimGroup[h]:dimGroup[h + 1]]
            pose_id1 = points_set[dimGroup[k]:dimGroup[k + 1]]
            d = np.stack([projected_distance(pose_id0, pose_id1, Fs[h, k]),
                          projected_distance(pose_id1, pose_id0, Fs[k, h]).T])               # both directions
            seen = np.isfinite(d)                                                             # CHANGED 1
            block = np.where(seen.sum(0) > 0, np.nansum(d, 0) / np.maximum(seen.sum(0), 1), DEFAULT_DIST)
            distance_matrix[dimGroup[h]:dimGroup[h + 1], dimGroup[k]:dimGroup[k + 1]] = block
            distance_matrix[dimGroup[k]:dimGroup[k + 1], dimGroup[h]:dimGroup[h + 1]] = block.T
    if distance_matrix.std() < 5:
        for i in range(distance_matrix.shape[0]):
            distance_matrix[i, i] = distance_matrix.mean()
    affinity_matrix = - (distance_matrix - distance_matrix.mean()) / distance_matrix.std()
    return 1 / (1 + np.exp(-5 * affinity_matrix))


def triangulate_pair(P0, P1, pts0, pts1):
    """cv2 two-view triangulation, 4 x 17 homogeneous; joints not seen in both views are NaN (CHANGED 1)."""
    ok = np.isfinite(pts0).all(-1) & np.isfinite(pts1).all(-1)
    X = cv2.triangulatePoints(P0, P1, np.where(np.isfinite(pts0), pts0, 0.).T.astype(np.float64).copy(),
                              np.where(np.isfinite(pts1), pts1, 0.).T.astype(np.float64).copy())
    X[:, ~ok] = np.nan
    return X


def get_min_reprojection_error(person, P, pose_mat, sub_imgid2cam):
    """Authors' get_min_reprojection_error: the pair of views whose triangulation reprojects best into all the views."""
    reproj_error = np.zeros((len(person), len(person)))
    for i, p0 in enumerate(person):
        for j, p1 in enumerate(person):
            X = triangulate_pair(P[sub_imgid2cam[p0]], P[sub_imgid2cam[p1]], pose_mat[p0], pose_mat[p1])
            this_error = 0.
            for pk in person:
                proj = P[sub_imgid2cam[pk]] @ X
                proj = proj[:2] / proj[2]                                                      # 2 x 17
                obs = pose_mat[pk].T
                m = np.isfinite(proj).all(0) & np.isfinite(obs).all(0)                         # CHANGED 1
                if m.sum() == 0:
                    this_error = np.nan
                    break
                this_error += np.sqrt(np.sum((proj[:, m] - obs[:, m]) ** 2) * J / m.sum())     # 17/n: CHANGED 1
            reproj_error[i, j] = this_error
    reproj_error[np.arange(len(person)), np.arange(len(person))] = np.inf
    reproj_error[np.isnan(reproj_error)] = np.inf
    x, y = np.where(reproj_error == reproj_error.min())
    return np.array([person[x[0]], person[y[0]]])


# ---------- the estimator (src/models/estimate3d.py, top-down path) ----------
def fundamental(K, RT):
    """src/m_utils/mem_dataset.py: F[i, j] with x_i^T F x_j = 0 (checked on our cameras), zero diagonal -> 1e-12."""
    def skew(x):
        return torch.tensor([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])

    def op(K_0, R_0, T_0, K_1, R_1, T_1):
        return torch.inverse(K_0).t() @ (R_0 @ R_1.t()) @ K_1.t() @ skew(
            K_1 @ R_1 @ R_0.t() @ (T_0 - R_0 @ R_1.t() @ T_1))
    C = len(K)
    F = torch.zeros(C, C, 3, 3)
    for i in range(C):
        for j in range(C):
            F[i, j] += op(torch.tensor(K[i]), torch.tensor(RT[i][:, :3]), torch.tensor(RT[i][:, 3]),
                          torch.tensor(K[j]), torch.tensor(RT[j][:, :3]), torch.tensor(RT[j][:, 3]))
            if F[i, j].sum() == 0:
                F[i, j] += 1e-12
    return F


def top_down(geo, matched_list, pose_mat, sub_imgid2cam, P):
    """_top_down_pose_kernel with use_mincut=False, use_bundle=False. Returns a list of 3 x 17 poses."""
    multi_pose3d = []
    for person in matched_list:
        Graph = geo[person][:, person].clone().numpy()
        Graph *= (1 - np.eye(Graph.shape[0]))
        if len(Graph) < 2:
            continue
        elif len(Graph) > 2:
            sub_imageid = get_min_reprojection_error(person, P, pose_mat, sub_imgid2cam)
        else:
            sub_imageid = person
        _, rank = torch.sort(geo[sub_imageid][:, sub_imageid].sum(dim=0))
        sub_imageid = sub_imageid[rank[:2].numpy()]
        X = triangulate_pair(P[sub_imgid2cam[sub_imageid[0]]], P[sub_imgid2cam[sub_imageid[1]]],
                             pose_mat[sub_imageid[0]], pose_mat[sub_imageid[1]])
        pose3d = X[:3] / (X[3] + 10e-6)
        if check_bone_length(pose3d):
            multi_pose3d.append(pose3d)
    return multi_pose3d


class MVPose:
    def __init__(self, scene, idx):
        self.idx = idx
        self.P = scene.P[idx].astype(np.float64)                 # projection matrices for this camera subset
        RT = np.zeros((len(idx), 3, 4))
        for l, c in enumerate(idx):
            R = scene.E[c, :3, :3].T                             # world -> camera, as Scene.P
            RT[l, :, :3], RT[l, :, 3] = R, -R @ scene.E[c, :3, 3]
        self.F = fundamental(scene.K[idx].astype(np.float32), RT.astype(np.float32)).numpy()

    def __call__(self, dets):
        """dets: one array per camera of the subset (people x 17 x 3, NaN = not seen) -> list of 12 x 3 poses."""
        counts = [len(d) for d in dets]
        if sum(counts) == 0:
            return []
        dimGroup = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        pose_mat = np.concatenate([d[..., :2] for d in dets if len(d)], axis=0).astype(np.float32)
        sub_imgid2cam = np.repeat(np.arange(len(dets)), counts)
        # metric 'Geometry only' (the authors' switch): W is the geometric affinity, no appearance term
        geo = geometry_affinity(pose_mat.copy(), self.F, dimGroup)
        W = torch.tensor(geo)
        W[torch.isnan(W)] = 0
        dg = torch.tensor(dimGroup)
        match_mat = matchSVT(W, dg, alpha=ALPHA_SVT, _lambda=LAMBDA_SVT, dual_stochastic_SVT=DUAL_STOCHASTIC)
        cols = torch.nonzero(torch.sum(match_mat, dim=0) > 1.9).reshape(-1)
        if len(cols) == 0:                                       # CHANGED 5: no multi-view match at all
            return []
        bin_match = (match_mat[:, cols] > 0.9).reshape(W.shape[0], -1)
        matched_list = [[] for _ in range(bin_match.shape[1])]
        for sub_imgid, row in enumerate(bin_match):
            if row.sum() != 0:
                pid = row.to(torch.uint8).argmax()                # CHANGED 4: argmax is not implemented for bool
                matched_list[pid].append(sub_imgid)
        matched_list = [np.array(i) for i in matched_list]
        poses = top_down(torch.tensor(geo), matched_list, pose_mat, sub_imgid2cam, self.P)
        return [p.T[5:].astype(np.float64) for p in poses]       # the 12 joints of common.JOINTS (COCO 5..16)


def main():
    ap = argparse.ArgumentParser(description='MVPose (geometry only, top-down) on the snapshots of a scene')
    ap.add_argument('scene')
    ap.add_argument('--net', required=True)
    ap.add_argument('--kind', default='2d', choices=['2d', '3d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--max-ticks', type=int, default=None)
    a = ap.parse_args()
    if a.kind != '2d':
        sys.exit('mvpose: it triangulates the 2D detections itself; use --kind 2d')
    sc = Scene(a.scene)
    idx = sorted(sc.camera_subset(a.cameras))
    snaps = sc.snapshots(a.net, '2d', cameras=[sc.cameras[i] for i in idx], raw=True)     # loading: not timed
    T = len(sc) if a.max_ticks is None else min(a.max_ticks, len(sc))
    frames = []
    t0 = time.perf_counter()
    model = MVPose(sc, idx)
    for t in range(T):
        poses = model([snaps[t][c] for c in idx])
        frames.append([(-1, p) for p in poses])
    seconds = time.perf_counter() - t0
    save_result(a.scene, METHOD, a.net, a.kind, a.cameras, frames, seconds)
    people = sum(len(f) for f in frames)
    print('%s %s %s %s: %d ticks, %d poses, %.3f s (%.1f ms/tick)' % (METHOD, a.scene, a.net, a.cameras, T, people,
                                                                  seconds, 1000 * seconds / max(T, 1)))


if __name__ == '__main__':
    main()
