"""Recursive Bayesian filtering for multiple human pose tracking from multiple cameras (Kwon, Tanke, Gall, ACCV 2020).

Origin: the official code, https://github.com/ohkwon718/bayesian-mvpose (MIT licence, commit 46ecdbe "release codes for
ACCV 2020"), built outside the repo in ~/.cache/paper/kwon/src (KWON_DIR overrides it). Its checkpoints come from the Google
Drive link of its README (three files, extracted into that folder; not in git). The paper's PDF is not reachable from here
(openaccess.thecvf.com refuses automatic downloads), so every number of the method below comes from the CODE; the values the
paper states were not checked against it.

Used unchanged: the tracker of pose_tracking/pose_tracking.py (learned motion model, completion network, particle weights from
the heatmaps and the part affinity fields, random search), the newcomer network (heatmap subtraction), the multi-view
association of view/openpose3d.py and the track bookkeeping of pose_tracking/postprocessing.py. Our loop is the loop of the
authors' tracking.py without the figures and the files (the per-frame order is the same).

Build (no sudo), once:
    uv venv --python /usr/bin/python3 ~/.cache/paper/kwon/.venv
    uv pip install --python ~/.cache/paper/kwon/.venv/bin/python --index-url https://download.pytorch.org/whl/cu126 torch torchvision
    uv pip install --python ~/.cache/paper/kwon/.venv/bin/python "numpy<2" scipy scikit-image opencv-python-headless matplotlib
    # code into ~/.cache/paper/kwon/src (git clone of the repo above); the three .pt files of the README link into that folder

Run (one scene, one camera subset; --missing skips a result already written; --check-device-fix checks the GPU code below):
    ~/.cache/paper/kwon/.venv/bin/python bench/paper/methods/kwon.py <scene> --net vitpose --kind 2d [--cameras k6+k10] [--missing]

INPUT ADAPTATION (the main difference: read it before comparing numbers). The method takes OpenPose heatmaps (25 channels) and
part affinity fields (PAFs, 52 channels) per camera, from a network. We have only the 17 COCO keypoints of every detection
with its confidence, so for every camera and tick we build those two inputs from our detections, in the authors' layout:
- OpenPose order of the 19 joints (pose_models/openpose.py): the 17 COCO keypoints; Neck = middle of the shoulders and Hip
  centre = middle of the hips (confidence = the lower of the two); the 6 foot channels stay empty, as in their maps.
- Heatmap: a Gaussian of the keypoint's confidence, sigma = 1 cell, overlaps take the maximum (OpenPose). Their peak threshold
  0.3 applies to it; ViTPose's own confidence threshold is 0.3 as well, as in the other methods.
- PAF: for every limb of view/openpose3d.py (IDXS_PAF_TO_JOINT, 20 limbs), the unit vector from the first joint to the second,
  on the cells within 1 cell of the segment where both joints are seen; overlaps averaged. Channels 2k (x) and 2k+1 (y).
- Grid: 46 rows, columns in the same proportion (1920x1080 -> 46x82; 1000x1002 -> 46x46). That is the output grid of OpenPose
  at its usual 368 px input with stride 8. Projections use P scaled to the grid, diag(cols/W, rows/H, 1)·P, as tracking.py
  does. The grid, sigma and the PAF width were fixed by this reasoning BEFORE any run and were not tuned.
- No network produced these maps: a joint the detector does not see is an empty cell, not a learned response. So the numbers
  are those of this method on OUR detections, not of the paper's pipeline with OpenPose.

OTHER CHOICES (the authors' code does not settle them for our data):
- World: metres, z up (scene.json), as the authors' limb lengths (LIMB_MEAN in metres). The scene's calibration, no axis change.
- Output joints: the method's 14 joints -> the 12 of common.JOINTS: Foot = ankle, Hand = wrist (same joints under their names).
  Neck and nose are not scored. A tick's output is, for every track that survives it and every newcomer, the weighted mean of
  its particles (the tracker's own output, as tracking.py saves it).
- Frame rate: one step per tick, as in the authors' per-frame loop. Their frame rate is not in the code, so no resampling
  (scene rates: 15 fps Panoptic, 12.5 fps H36M). This is the choice most likely to matter for the motion model; it is not tuned.
- A new segment (take) resets the tracker, the motion model's memory (h_keeping) and the identities, as the other methods do.
- Checkpoints: legacy torch pickles, which torch.load(weights_only=True) refuses. load_models() reads them with a restricted
  unpickler (only tensor rebuilding and OrderedDict; no code runs), checked by strict state-dict loading of the three files.
  torch.load is replaced only while the models are built.
- Seed: torch and numpy seeded with --seed (default 0). Repeatability across runs was not checked (the GPU kernels may differ).
- Time: only the method (prediction, update, tracker, newcomers and their networks), one process, one CPU thread, the GPU for
  the tensor work (CUDA); not the synthesis of the maps, not loading, not writing. Peak GPU memory is printed with the time.

GPU (the authors' code is written for CUDA; on CUDA it gives different, wrong numbers in four places, so those are patched
here, and only here, with the same arithmetic; --check-device-fix compares each patched function with the authors' original
on the CPU, on the same inputs: all agree to float32 precision):
- index tensors on the device (torch.arange / torch.from_numpy were on the CPU) in get_hm_on_projected_3d_ptpoints and
  integrate_paf_along_two_3d_ptpoints;
- in-place divisions whose divisor is a view of the tensor being divided (xy1 /= xy1[..., -1:], c /= c[..., -1, None] in
  resample_idx, x_ /= x_[..., 3:4] in the completion network): written out of place;
- HeatmapSubtractor.get_newcomer on the device of its model (it mixed CPU and CUDA tensors), one camera at a time (memory only);
  TF32 convolutions off, as on the CPU;
- the completion network in chunks of 16 candidate poses (memory only: the network acts row by row; the order of the dropout
  random numbers changes, the statistics do not). The GPU is shared with other jobs: the peak memory of one run is about 0.5 GB.

PARAMETERS. The authors' own: the defaults of tracking.py's argparse, which the released code uses: 600 particles per track
(585 with 10 cameras, the pairs rule of the code), p_prediction 0.8, p_completion 0.7, eps 0.1, 100 random-search samples,
std_joint 0.03 m, thold_trigger -7, thold_kill -9, n_frames_keep 10, thold_hm_peak 0.3, thold_sv 15, thold_dist_joint 0.05 m,
thold_paf 0.7, least_joint_num 5, num_sample_paf 10. thold_sv depends on the units of the grid (its residual is in grid cells),
so it was checked on dev_haggling and dev_sports only, first 150 ticks, against 2: on dev_sports the mean error rises from
51 to 63 mm with 2, on dev_haggling it does not change; 15 is kept (no adaptation). --thold-sv exists for that check only.
The changes of the input above are the only adaptations; nothing else was tuned on any scene.
COVARIANCE (kwon__<net>__2d__<cams>.cov.npz, keys tick, id, cov N x 12 x 3 x 3 in m^2, same rows as the result): the sample
covariance of the particles of the track on that tick (after its update), per joint, around their unweighted mean.

Licences: the code is MIT, the checkpoints are for research use as their README says; nothing of them is in git.
"""
import argparse
import collections
import os
import pickle
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                    # bench/paper, for common.py
import common as C  # noqa: E402

KWON_DIR = os.environ.get('KWON_DIR', os.path.expanduser('~/.cache/paper/kwon/src'))

# authors' parameters (tracking.py argparse defaults)
NUM_SAMPLE_POSE, P_COMPLETION, P_PREDICTION, EPS = 600, 0.7, 0.8, 0.1
NUM_RANDOM_SEARCH, STD_JOINT = 100, 0.03
THOLD_KILL, THOLD_TRIGGER, N_FRAMES_KEEP = -9, -7, 10
THOLD_HM_PEAK, THOLD_SV, THOLD_DIST_JOINT, THOLD_PAF = 0.3, 15.0, 0.05, 0.7
LEAST_JOINT_NUM, NUM_SAMPLE_PAF = 5, 10
# our adaptation (see the header)
GRID_ROWS, GAUSS_SIGMA, PAF_HALF_WIDTH = 46, 1.0, 1.0
PEAK_MB = 0.0                                            # peak GPU memory of the last run (reported)
CHUNK_CLUSTERS = 16                                      # candidate poses per completion call (memory only, see _device_fix)

# OpenPose index (pose_models/openpose.py) -> COCO index (common.COCO); Neck and Hip centre are derived
OP_FROM_COCO = {0: 0, 2: 6, 3: 8, 4: 10, 5: 5, 6: 7, 7: 9, 9: 12, 10: 14, 11: 16, 12: 11, 13: 13, 14: 15,
                15: 2, 16: 1, 17: 4, 18: 3}
N_OP, N_HM, N_PAF = 19, 25, 52
# the 12 joints of common.JOINTS (COCO[5:]) as indices of the 14 of the method (pose_models/simplified.py)
SIMPL_OF_COMMON = [6, 9, 7, 10, 8, 11, 0, 3, 1, 4, 2, 5]


def _authors():
    """The authors' modules, imported once (their paths are relative to KWON_DIR)."""
    sys.path.insert(0, KWON_DIR)
    from view.openpose3d import IDXS_PAF_TO_JOINT
    from view.stereo import get_fundamental_matrix_from_camera_matrix
    from pose_models.pose_utils import get_trasforming_indices, trans_dict_to_flagged_np
    import pose_models.openpose as pose_op
    import pose_models.simplified as pose_simpl
    from pose_tracking.pose_tracking import PoseTracking, eval_pose
    from pose_tracking.postprocessing import Tracker
    from view.openpose3d import get_pose3Ds_from_multi_hms
    from heatmap_subtraction.heatmap_subtraction import HeatmapSubtractor
    return dict(IDXS_PAF_TO_JOINT=IDXS_PAF_TO_JOINT, fund=get_fundamental_matrix_from_camera_matrix,
                idx_op_to_simpl=get_trasforming_indices(pose_op.JOINT_NAMES, pose_simpl.JOINT_NAMES),
                flagged=trans_dict_to_flagged_np, PoseTracking=PoseTracking, eval_pose=eval_pose, Tracker=Tracker,
                get_pose3Ds=get_pose3Ds_from_multi_hms, HeatmapSubtractor=HeatmapSubtractor)


# ----------------- CUDA: index tensors on the device (the authors' functions index CUDA tensors with CPU ones) -----------------
def _device_fix(a):
    """The authors' functions, on CUDA, with the same arithmetic as on the CPU (their CPU results are the reference):
    - index tensors on the device (torch.arange and torch.from_numpy were on the CPU);
    - three in-place divisions whose divisor is a view of the tensor being divided (xy1 /= xy1[..., -1:],
      c /= c[..., -1, None], x_ /= x_[..., 3:4]) give wrong values on CUDA: written out of place here;
    - HeatmapSubtractor.get_newcomer on the device of its model (it mixed CPU and CUDA tensors).
    Checked against the originals run on the CPU with --check-device-fix."""
    import torch
    import view.openpose3d as O

    def hm(xyz, idx_hm, hmss, camera_matrixs):
        device = xyz.device
        v, _, h, w = hmss.shape
        n = len(idx_hm)
        xyz1 = torch.ones(n, 4).to(device)
        xyz1[:, :-1] = xyz
        xy1 = (xyz1[:, None, None, ...] @ camera_matrixs.transpose(-1, -2)).squeeze(-2)
        xy1 = xy1 / xy1[..., -1:]                      # out of place: in place, the divisor is a view of xy1 and CUDA differs
        xy = torch.round(xy1[..., :2]).long()
        bool_in = ((xy >= 0) & (xy < torch.tensor([w, h], dtype=torch.long).to(device))).all(-1)
        idx_v = torch.arange(v, device=device).repeat(n, 1)[bool_in]
        idx_j = torch.from_numpy(idx_hm[:, None]).to(device).repeat(1, v)[bool_in]
        idx_h = xy[..., 1][bool_in].long()
        idx_w = xy[..., 0][bool_in].long()
        hm_pose = torch.zeros(n, v).to(device)
        hm_pose[bool_in] = hmss[idx_v, idx_j, idx_h, idx_w]
        return hm_pose

    def paf(xyz_from, xyz_to, idx_paf, pafss, camera_matrixs, n_sample=10):
        device = xyz_from.device
        n = len(xyz_from)
        v, _, h, w = pafss.shape
        xyz1_from = torch.ones(n, 4).to(device)
        xyz1_from[:, :-1] = xyz_from
        xyz1_to = torch.ones(n, 4).to(device)
        xyz1_to[:, :-1] = xyz_to
        xyz1_sample = xyz1_from[:, None, :] + (xyz1_to - xyz1_from)[:, None, :] * (torch.arange(1, n_sample + 1, dtype=torch.float).to(device) / (n_sample + 1))[None, :, None]
        xy1_sample = xyz1_sample[:, None, ...] @ camera_matrixs.transpose(-1, -2)
        xy1_sample = xy1_sample / xy1_sample[..., -1:]   # out of place, as above
        xy_sample = torch.round(xy1_sample[..., :2]).long()
        bool_in = ((xy_sample >= 0) & (xy_sample < torch.tensor([w, h], dtype=torch.long).to(device))).all(-1)
        vec = xy1_sample[..., -1, :2] - xy1_sample[..., 0, :2]
        vec_norm = vec.norm(p=2, dim=-1)
        idx = vec_norm != 0
        vec[idx] /= vec_norm[idx][:, None]
        vec = vec[..., None, :].repeat(1, 1, n_sample, 1)[bool_in]
        idx_v = torch.arange(v, device=device)[None, :, None].repeat(n, 1, n_sample)[bool_in][..., None]
        idx_p = torch.from_numpy(np.tile(np.column_stack([idx_paf * 2, idx_paf * 2 + 1])[:, None, None, :], (1, v, n_sample, 1))).to(device)[bool_in]
        idx_h = xy_sample[bool_in][..., 1, None]
        idx_w = xy_sample[bool_in][..., 0, None]
        paf_sample = torch.zeros((n, v, n_sample)).to(device)
        paf_sample[bool_in] = (pafss[idx_v, idx_p, idx_h, idx_w] * vec).sum(1)
        return paf_sample.mean(-1)

    def resample_idx(self, w, n_resample=None):
        # pose_tracking.PoseTracking.resample_idx with c = c / c[..., -1, None] out of place (see above)
        if n_resample is None:
            n_resample = self.s
        n, s_ = w.shape
        w_sum = w.sum(-1)
        idx_n = w_sum != 0.0
        n_valid = len(idx_n)
        w[idx_n] /= w_sum[idx_n, None]
        c = torch.cumsum(w[idx_n], dim=1)
        c = c / c[..., -1, None]
        r = torch.FloatTensor(n_valid, 1).uniform_(0, 1. / n_resample)
        u = ((torch.arange(n_resample, dtype=torch.float) / n_resample)[None, :] + r).to(w.device)
        return (c[:, None, :] < u[:, :, None]).sum(-1)

    def completion_forward(self, x, p=0.5, dropout=True, **kwargs):
        # completion_fc.PoseCompletion.forward with x_ = x_ / x_[..., 3:4] out of place (see above)
        n, s_, j, _ = x.shape
        x = x.view(n * s_, j, 4)
        x_ = x.sum(dim=1)
        x_ = x_ / x_[..., 3:4]
        x = x.clone()
        x[..., :3] -= x_[..., None, :3]
        x[..., :3] *= x[..., 3:4]
        x = self.backbonn(x.view(n * s_, -1), p=p, dropout=dropout)
        return x.view(n, s_, j, 3) + x_.view(n, s_, 1, 4)[..., :3]

    import heatmap_subtraction.heatmap_subtraction as HS

    def get_newcomer(self, batch_simpl3Ds, idxs_part, hmss, camera_matrixs):
        # heatmap_subtraction.HeatmapSubtractor.get_newcomer on the device of the model (the original mixes CPU and CUDA
        # tensors and divides in place through a view, as above)
        device = self.device
        v, j, h, w = hmss.shape
        n, s_ = batch_simpl3Ds.shape[:2]
        N = n * s_
        batch_xyz = batch_simpl3Ds.reshape(N, 14, 3).transpose(0, 1)
        batch_xyz1 = torch.cat((batch_xyz, torch.ones(14, N, 1, device=batch_xyz.device).type(batch_xyz.type())), -1)
        batch_xy1 = (camera_matrixs[:, None, None, ...] @ batch_xyz1[None, ..., None])[..., 0]
        batch_xy1 = batch_xy1 / batch_xy1[..., -1:]
        batch_xy = torch.round(batch_xy1[..., :-1]).short()
        x1 = torch.from_numpy(hmss).float().to(device)
        x2 = torch.zeros(hmss.shape, device=device)
        bool_in = ((batch_xy >= 0).prod(-1) * (batch_xy < torch.tensor([w, h], device=batch_xy.device).type(batch_xy.type())).prod(-1)).byte()
        idx_v = torch.arange(v, device=device)[:, None, None].expand((v, 14, N))[bool_in.to(device)].long()
        idx_j = torch.tensor(idxs_part, device=device)[None, :, None].expand((v, 14, N))[bool_in.to(device)].long()
        idx_h = batch_xy[bool_in][..., 1].long().to(device)
        idx_w = batch_xy[bool_in][..., 0].long().to(device)
        x2[idx_v, idx_j, idx_h, idx_w] = 1.0
        x = torch.cat((x1.view(v * j, 1, h, w), x2.view(v * j, 1, h, w)), 1)
        # one camera at a time: the network is per-map (BatchNorm in eval mode), the result is the same, the peak memory is v times lower
        return torch.cat([self.model(x[k * j:(k + 1) * j]) for k in range(v)], 0).view(v, j, h, w)

    HS.HeatmapSubtractor.get_newcomer = get_newcomer
    import pose_tracking.pose_tracking as PT

    def completion(self, clusters_simplified3Ds, p=0.0, dropout=False):
        # PoseTracking.completion in chunks of CHUNK_CLUSTERS candidate poses: the network acts on each row alone, so only
        # the order of the dropout random numbers changes; the memory no longer grows with the number of candidates
        if len(clusters_simplified3Ds) == 0:
            return torch.zeros(0, self.s, 14, 3).to(self.device)
        out = []
        for i in range(0, len(clusters_simplified3Ds), CHUNK_CLUSTERS):
            batch = self.trans_clusters_to_batch(clusters_simplified3Ds[i:i + CHUNK_CLUSTERS])
            out.append(self.model_pc(torch.tensor(batch, dtype=torch.float).to(self.device), p=p, dropout=dropout))
        return torch.cat(out)

    import pose_tracking.pose_tracking as PT
    import pose_prediction.completion_fc as CF
    O.get_hm_on_projected_3d_ptpoints = hm
    PT.PoseTracking.completion = completion
    O.integrate_paf_along_two_3d_ptpoints = paf
    PT.PoseTracking.resample_idx = resample_idx
    CF.PoseCompletion.forward = completion_forward
    return dict(hm=hm, paf=paf, resample_idx=resample_idx, completion_forward=completion_forward, get_newcomer=get_newcomer,
                completion=completion)


# ----------------- checkpoints: legacy torch pickles, read without running code -----------------
DTYPES = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'LongStorage': np.int64, 'IntStorage': np.int32,
          'HalfStorage': np.float16, 'BoolStorage': np.bool_, 'ByteStorage': np.uint8}


class _Storage:
    def __init__(self, key):
        self.key = key


class _Rebuild:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, int(offset), tuple(size), tuple(stride)


def _rebuild_tensor(storage, offset, size, stride, *rest):
    return _Rebuild(storage, offset, size, stride)


class _Unpickler(pickle.Unpickler):
    ALLOWED = {('collections', 'OrderedDict'): collections.OrderedDict,
               ('torch._utils', '_rebuild_tensor_v2'): _rebuild_tensor,
               ('torch._utils', '_rebuild_tensor'): _rebuild_tensor}

    def __init__(self, f):
        super().__init__(f)
        self.dtypes = {}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return self.ALLOWED[(module, name)]
        if module == 'torch' and name in DTYPES:
            return name
        raise pickle.UnpicklingError('refused global %s.%s' % (module, name))

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and len(pid) >= 3 and pid[0] == 'storage' and pid[1] in DTYPES):
            raise pickle.UnpicklingError('refused persistent id')
        self.dtypes[pid[2]] = DTYPES[pid[1]]
        return _Storage(pid[2])


def load_state(path):
    """The checkpoint as a dict of tensors (torch's legacy layout: magic, protocol, system info, object, keys, bytes)."""
    import torch
    with open(path, 'rb') as f:
        up = _Unpickler(f)
        assert up.load() == torch.serialization.MAGIC_NUMBER, 'not a legacy torch checkpoint'
        up.load()
        up.load()
        obj = up.load()
        keys = up.load()
        raw = {}
        for key in keys:
            (numel,) = struct.unpack('<q', f.read(8))
            dtype = up.dtypes[key]
            raw[key] = np.frombuffer(f.read(numel * np.dtype(dtype).itemsize), dtype=dtype).copy()

    def build(x):
        if isinstance(x, _Rebuild):
            return torch.as_strided(torch.from_numpy(raw[x.storage.key]), x.size, x.stride, x.offset)
        if isinstance(x, dict):
            return type(x)((k, build(v)) for k, v in x.items())
        if isinstance(x, list):
            return [build(v) for v in x]
        return x
    return build(obj)


def load_models(n_camera, device):
    import torch
    a = _authors()
    if torch.device(device).type == 'cuda':
        _device_fix(a)
    real_load, cwd = torch.load, os.getcwd()
    torch.load = lambda path, *args, **kwargs: load_state(path)
    os.chdir(KWON_DIR)                                   # the authors' checkpoint paths are relative
    try:
        pp = a['PoseTracking'](os.path.join(KWON_DIR, 'pose_prediction', 'setup.json'), n_camera=n_camera,
                               n_sample=int(NUM_SAMPLE_POSE / (n_camera * (n_camera - 1) // 2)) * (n_camera * (n_camera - 1) // 2),
                               device=device, n_random_search=NUM_RANDOM_SEARCH)
        hs = a['HeatmapSubtractor'](os.path.join(KWON_DIR, 'heatmap_subtraction', 'setup.json'), device=torch.device(device))
    finally:
        torch.load = real_load
        os.chdir(cwd)
    return a, pp, hs


# ----------------- input: heatmaps and PAFs from our 2D detections -----------------
def grid_of(scene_size_wh, rows=GRID_ROWS):
    W, H = scene_size_wh
    return rows, int(round(rows * W / H))


def op_joints(people):
    """people: n x 17 x 3 (u, v, confidence; not seen = NaN, 0) -> n x 19 x 3 in OpenPose order, NaN where absent."""
    out = np.full((len(people), N_OP, 3), np.nan)
    for op, c in OP_FROM_COCO.items():
        out[:, op] = people[:, c]
    for op, (p, q) in {1: (5, 6), 8: (11, 12)}.items():
        out[:, op, :2] = (people[:, p, :2] + people[:, q, :2]) / 2
        out[:, op, 2] = np.minimum(people[:, p, 2], people[:, q, 2])
    return out


def build_inputs(snap, cams, sizes, grids, paf_pairs):
    """snap: {camera index: people x 17 x 3}. -> hmss (v x 25 x rows x cols), pafss (v x 52 x rows x cols) for the cameras."""
    hmss, pafss = [], []
    for c in cams:
        rows, cols = grids[c]
        W, H = sizes[c]
        hm = np.zeros((N_HM, rows, cols))
        paf_sum = np.zeros((N_PAF // 2, 2, rows, cols))
        paf_n = np.zeros((N_PAF // 2, rows, cols))
        X, Y = np.meshgrid(np.arange(cols), np.arange(rows))
        kp = op_joints(np.asarray(snap[c], float).reshape(-1, 17, 3))
        for person in kp:
            seen = np.isfinite(person[:, 0]) & np.isfinite(person[:, 1]) & (person[:, 2] > 0)
            g = person[:, :2] * np.array([cols / W, rows / H])          # grid coordinates (x, y)
            for j in np.flatnonzero(seen):
                d2 = (X - g[j, 0]) ** 2 + (Y - g[j, 1]) ** 2
                hm[j] = np.maximum(hm[j], person[j, 2] * np.exp(-d2 / (2 * GAUSS_SIGMA ** 2)))
            for k, a_, b_ in paf_pairs:
                if not (seen[a_] and seen[b_]):
                    continue
                p0, p1 = g[a_], g[b_]
                length = np.linalg.norm(p1 - p0)
                if length == 0:
                    continue
                u = (p1 - p0) / length
                t = np.clip(((X - p0[0]) * (p1 - p0)[0] + (Y - p0[1]) * (p1 - p0)[1]) / length ** 2, 0, 1)
                dist2 = (X - (p0[0] + t * (p1 - p0)[0])) ** 2 + (Y - (p0[1] + t * (p1 - p0)[1])) ** 2
                m = dist2 <= PAF_HALF_WIDTH ** 2
                paf_sum[k, 0][m] += u[0]
                paf_sum[k, 1][m] += u[1]
                paf_n[k][m] += 1
        paf = paf_sum / np.maximum(paf_n, 1)[:, None]            # overlaps averaged; empty cells stay 0
        pafs = np.zeros((N_PAF, rows, cols))
        pafs[0::2] = paf[:, 0]                                   # channel 2k: x of limb k, 2k+1: y
        pafs[1::2] = paf[:, 1]
        hmss.append(hm)
        pafss.append(pafs)
    return np.array(hmss), np.array(pafss)


def grid_projections(scene, cams, grids):
    """C x 3 x 4 projections into the heatmap grid (diag(cols/W, rows/H, 1) P), as tracking.py."""
    out = []
    for c in cams:
        rows, cols = grids[c]
        W, H = scene.size[c]
        out.append(np.diag([cols / W, rows / H, 1.0]) @ scene.P[c])
    return np.array(out)


# ----------------- the tracking loop (tracking.py without figures and files) -----------------
def run(scene, snaps, cams, max_ticks=None, seed=0, device_name='cuda', thold_sv=THOLD_SV, grid_rows=GRID_ROWS):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cudnn.allow_tf32 = False             # float32 convolutions, as on the CPU
    device = torch.device(device_name if (device_name != 'cuda' or torch.cuda.is_available()) else 'cpu')
    v = len(cams)
    a, pp, hs = load_models(v, device)
    grids = {c: grid_of(scene.size[c], grid_rows) for c in cams}
    assert len({grids[c] for c in cams}) == 1, 'the cameras of a run share one grid (one image size)'
    sizes = {c: tuple(scene.size[c]) for c in cams}
    P_hp = grid_projections(scene, cams, grids)
    P_hp_t = torch.from_numpy(P_hp).float().to(device)
    fund = a['fund'](P_hp)
    idx = a['idx_op_to_simpl']
    paf_pairs = [(int(k), int(p_), int(q_)) for k, p_, q_ in a['IDXS_PAF_TO_JOINT']]   # limb k: from p_ to q_
    snaps = snaps if max_ticks is None else snaps[:max_ticks]
    n_sample = pp.s
    T = len(snaps)

    frames, covs, seconds = [], [], 0.0
    batch = torch.zeros(0, n_sample, 14, 3, device=device)
    ids_track, id_new = [], 0
    tracks = a['Tracker'](THOLD_TRIGGER, THOLD_KILL, N_FRAMES_KEEP, P_hp, 1.0)
    for t in range(T):
        if t and scene.segment[t] != scene.segment[t - 1]:
            tracks = a['Tracker'](THOLD_TRIGGER, THOLD_KILL, N_FRAMES_KEEP, P_hp, 1.0)
            batch = torch.zeros(0, n_sample, 14, 3, device=device)
            ids_track, id_new = [], 0
            pp.model_pp.h_keeping, pp.model_pp.ids_keeping = None, np.empty(0)
        snap = {c: snaps[t][c] for c in cams}
        hmss, pafss = build_inputs(snap, cams, sizes, grids, paf_pairs)
        hmss_t = hmss.copy()
        hmss_t[:, 0] = np.max(hmss_t[:, (0, -4, -3, -2, -1)], 1)
        hmss_t_t = torch.from_numpy(hmss_t).float().to(device)
        pafss_t = torch.from_numpy(pafss).float().to(device)

        t0 = time.perf_counter()
        batch = pp.prediction(batch, p=P_PREDICTION, dropout=True, ids=ids_track)
        batch = pp.update(batch, ids_track, idx, hmss_t_t, pafss_t, P_hp_t, std_joint=STD_JOINT, eps=EPS)
        ids_track, batch, means = tracks.update(t, ids_track, batch, idx, hmss_t_t, pafss_t, P_hp_t)
        out = [(i, m, batch[k]) for k, (i, m) in enumerate(zip(ids_track, means))]

        batch_new = torch.zeros(0, n_sample, 14, 3, device=device)
        n_prev = -1
        while True:
            hmss_new = hs.get_newcomer(torch.cat((batch, batch_new)), idx, hmss, P_hp_t).cpu().numpy()
            op3d, _, _ = a['get_pose3Ds'](hmss_new, pafss, P_hp, fund, thold_paf=THOLD_PAF,
                                          min_num_of_joint=LEAST_JOINT_NUM, thold_cluster=THOLD_DIST_JOINT,
                                          thold_hm_peak=THOLD_HM_PEAK, thold_sv=thold_sv, num_sample_paf=NUM_SAMPLE_PAF)
            op3d = [{k: p[k] for k in p if k in idx} for p in op3d]
            op3d = [p for p in op3d if len(p) >= LEAST_JOINT_NUM]
            n_temporal = len(op3d)
            if n_temporal == 0 or n_temporal == n_prev:
                break
            n_prev = n_temporal
            fl = np.array([a['flagged'](p, idx) for p in op3d])
            clusters = [[f] for f in fl]
            complete = pp.completion(clusters, p=P_COMPLETION, dropout=True)
            w = a['eval_pose'](complete.cpu().numpy(), idx, hmss_new, pafss, P_hp)
            best = complete[np.unravel_index(w.argmax(), w.shape)[0], None]
            best = pp.update(best, None, idx, hmss_t_t, pafss_t, P_hp_t, std_joint=STD_JOINT, eps=EPS)
            batch_new = torch.cat((batch_new, best))
        if len(batch_new) > 0:
            n_new = len(batch_new)
            ids_new = list(range(id_new, id_new + n_new))
            ids_new, batch_new, means_new = tracks.update(t, ids_new, batch_new, idx, hmss_t_t, pafss_t, P_hp_t)
            out += [(i, m, batch_new[k]) for k, (i, m) in enumerate(zip(ids_new, means_new))]
            batch = torch.cat((batch, batch_new))
            ids_track = ids_track + ids_new
            id_new += n_new
        seconds += time.perf_counter() - t0

        frame, cov = [], []
        for i, m, particles in out:
            p = particles.cpu().numpy().astype(float)[:, SIMPL_OF_COMMON]        # s x 12 x 3
            c = p - p.mean(0)
            frame.append((int(i), np.asarray(m, float)[SIMPL_OF_COMMON]))
            cov.append(np.einsum('sji,sjk->jik', c, c) / (len(p) - 1))
        frames.append(frame)
        covs.append(cov)
    global PEAK_MB
    PEAK_MB = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == 'cuda' else 0.0
    return frames, covs, seconds, T


def check_device_fix():
    """Each patched function on CUDA against the authors' original on the CPU, same inputs (dropout off, same seed)."""
    import torch
    if not torch.cuda.is_available():
        print('no CUDA device: nothing to compare')
        return {}
    torch.backends.cudnn.allow_tf32 = False
    a = _authors()
    import view.openpose3d as O
    import pose_tracking.pose_tracking as PT
    import pose_prediction.completion_fc as CF
    import heatmap_subtraction.heatmap_subtraction as HS
    orig_nc = HS.HeatmapSubtractor.get_newcomer
    orig = dict(hm=O.get_hm_on_projected_3d_ptpoints, paf=O.integrate_paf_along_two_3d_ptpoints,
                resample_idx=PT.PoseTracking.resample_idx, completion_forward=CF.PoseCompletion.forward,
                completion=PT.PoseTracking.completion)
    fixed = _device_fix(a)
    rng = np.random.default_rng(0)
    cuda, cpu = torch.device('cuda'), torch.device('cpu')
    v, n = 5, 300
    cams = torch.tensor(rng.normal(size=(v, 3, 4)) * 300).float()
    hmss = torch.tensor(rng.uniform(size=(v, N_HM, 46, 82))).float()
    pafss = torch.tensor(rng.uniform(-1, 1, size=(v, N_PAF, 46, 82))).float()
    xyz = torch.tensor(rng.normal(size=(n, 3)) * 2).float()
    xto = xyz + torch.tensor(rng.normal(size=(n, 3)) * 0.3).float()
    idx = rng.integers(0, N_HM, size=n)
    k = rng.integers(0, 20, size=n)
    res = {}
    res['hm'] = float((orig['hm'](xyz, idx, hmss, cams) - fixed['hm'](xyz.to(cuda), idx, hmss.to(cuda), cams.to(cuda)).cpu()).abs().max())
    res['paf'] = float((orig['paf'](xyz, xto, k, pafss, cams, n_sample=3)
                        - fixed['paf'](xyz.to(cuda), xto.to(cuda), k, pafss.to(cuda), cams.to(cuda), n_sample=3).cpu()).abs().max())
    w = torch.tensor(rng.uniform(size=(40, 600))).float()
    torch.manual_seed(1)
    r_ref = orig['resample_idx'](_Holder(600), w.clone())
    torch.manual_seed(1)
    r_got = fixed['resample_idx'](_Holder(600), w.clone().to(cuda)).cpu()
    res['resample_idx (indices differing)'] = int((r_ref != r_got).sum())
    comp_in = torch.tensor(rng.uniform(size=(20, 600, 14, 4))).float()
    comp_in[..., 3] = torch.tensor(rng.uniform(0.1, 1, size=(20, 600, 14))).float()
    m_cpu = CF.PoseCompletion(CF.fc_dropout([56, 2048, 2048, 2048, 42]))
    m_cpu.eval()
    ref = orig['completion_forward'](m_cpu, comp_in[:4], p=0.0, dropout=False)
    m_gpu = CF.PoseCompletion(CF.fc_dropout([56, 2048, 2048, 2048, 42])).to(cuda)
    m_gpu.load_state_dict(m_cpu.state_dict()); m_gpu.eval()
    got = fixed['completion_forward'](m_gpu, comp_in[:4].to(cuda), p=0.0, dropout=False).cpu()
    res['completion (max abs, m)'] = float((ref - got).abs().max())
    import heatmap_subtraction.heatmap_subtraction as HS
    cwd = os.getcwd()
    os.chdir(KWON_DIR)                                   # the checkpoint path of the setup file is relative
    try:
        hs_cpu = a['HeatmapSubtractor'](os.path.join(KWON_DIR, 'heatmap_subtraction', 'setup.json'), device=cpu)
        hs_gpu = a['HeatmapSubtractor'](os.path.join(KWON_DIR, 'heatmap_subtraction', 'setup.json'), device=cuda)
    finally:
        os.chdir(cwd)
    hs_gpu.model.load_state_dict(hs_cpu.model.state_dict())
    pose = torch.tensor(rng.uniform(-1, 1, size=(2, 30, 14, 3))).float()
    pose[..., 2] += 1.0
    P3 = torch.tensor(rng.normal(size=(v, 3, 4)) * 200).float()
    hm_np = rng.uniform(size=(v, N_HM, 46, 82))
    ref_nc = hs_cpu.get_newcomer(pose, idx_list := [int(q) for q in range(14)], hm_np, P3)
    got_nc = fixed['get_newcomer'](hs_gpu, pose.to(cuda), idx_list, hm_np, P3.to(cuda)).cpu()
    res['newcomer CNN (max abs)'] = float((ref_nc - got_nc).abs().max())
    clus = []
    for _ in range(40):
        f = rng.uniform(-1, 1, size=(14, 4))
        f[:, 3] = (rng.uniform(size=14) > 0.3).astype(float)     # flagged joints, as trans_dict_to_flagged_np gives
        clus.append([f])
    pt_cpu = PT.PoseTracking.__new__(PT.PoseTracking)
    pt_cpu.s, pt_cpu.device, pt_cpu.model_pc = 600, cpu, m_cpu
    pt_gpu = PT.PoseTracking.__new__(PT.PoseTracking)
    pt_gpu.s, pt_gpu.device, pt_gpu.model_pc = 600, cuda, m_gpu
    ref_c = orig['completion'](pt_cpu, clus, p=0.0, dropout=False)
    got_c = fixed['completion'](pt_gpu, clus, p=0.0, dropout=False).cpu()
    res['completion chunked (max abs, m)'] = float((ref_c - got_c).abs().max())
    O.get_hm_on_projected_3d_ptpoints, O.integrate_paf_along_two_3d_ptpoints = orig['hm'], orig['paf']
    HS.HeatmapSubtractor.get_newcomer = orig_nc
    PT.PoseTracking.resample_idx, CF.PoseCompletion.forward = orig['resample_idx'], orig['completion_forward']
    PT.PoseTracking.completion = orig['completion']
    print('device fix, CUDA against the CPU originals:', res)
    return res


class _Holder:
    """Only the attribute resample_idx reads (self.s)."""
    def __init__(self, s):
        self.s = s


def main():
    ap = argparse.ArgumentParser(description='Kwon et al. (ACCV 2020): recursive Bayesian multi-person tracking, 2D input')
    ap.add_argument('--check-device-fix', action='store_true', help='compare the CUDA index fix with the originals and exit')
    ap.add_argument('scene', nargs='?')
    ap.add_argument('--net')
    ap.add_argument('--kind', default='2d', choices=['2d', '3d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--max-ticks', type=int, default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--thold-sv', type=float, default=THOLD_SV, help='exploration only: the authors default is 15')
    ap.add_argument('--grid-rows', type=int, default=GRID_ROWS, help='exploration only: the default is 46 (OpenPose at 368 px)')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'], help='cuda when available (default), as the code does')
    ap.add_argument('--missing', action='store_true', help='skip when the result is already written')
    a = ap.parse_args()
    if a.check_device_fix:
        check_device_fix()
        return
    if a.scene is None or a.net is None:
        ap.error('scene and --net are required')
    if a.kind != '2d':
        sys.exit('kwon: not applicable to --kind %s, the method takes 2D detections (use --kind 2d)' % a.kind)
    label = a.cameras if a.max_ticks is None else '%s_t%d' % (a.cameras, a.max_ticks)
    path = C.result_path(a.scene, 'kwon', a.net, a.kind, label)
    cov_path = path[:-4] + '.cov.npz'
    if a.missing and os.path.exists(path) and os.path.exists(cov_path):
        print('kwon %s %s %s cameras=%s: already written, skipped' % (a.scene, a.net, a.kind, label))
        return
    scene = C.Scene(a.scene)
    cams = scene.camera_subset(a.cameras)
    snaps = scene.snapshots(a.net, '2d', a.cameras)
    frames, covs, seconds, T = run(scene, snaps, cams, a.max_ticks, a.seed, a.device, a.thold_sv, a.grid_rows)
    C.save_result(a.scene, 'kwon', a.net, a.kind, label, frames, seconds)
    rows = [(k, i, c) for k, cov in enumerate(covs) for (i, _), c in zip(frames[k], cov)]
    tmp = '%s.%d.tmp.npz' % (cov_path[:-4], os.getpid())
    np.savez_compressed(tmp, tick=np.array([r[0] for r in rows], np.int32), id=np.array([r[1] for r in rows], np.int64),
                        cov=np.array([r[2] for r in rows], np.float64).reshape(-1, 12, 3, 3))
    os.replace(tmp, cov_path)
    print('kwon %s %s %s cameras=%s ticks=%d time=%.2f s (%.2f ms/tick, peak GPU %.0f MiB) -> %s' % (
        a.scene, a.net, a.kind, label, T, seconds, 1000 * seconds / max(T, 1), PEAK_MB, path))


if __name__ == '__main__':
    main()
