"""Faster VoxelPose (Ye, Zhu, Wang, Wu, Wang, ECCV 2022, arXiv:2207.10955): volumetric 3D pose from the RGB images, with the
AUTHORS' weights and no training. Their code (https://github.com/AlvinYH/Faster-VoxelPose, MIT licence, as the VoxelPose it
builds on) is cloned in ~/.cache/paper/voxelpose/repo; the weights come from the
authors' Google Drive links in its README (Panoptic model jln64, and the ResNet-50 backbone fine-tuned on Panoptic and MPII).
Nothing is copied into the repo: this file only imports the authors' model code from the clone.

Build, once (no sudo; torch 2.7 with CUDA 12.6 instead of the 1.12 of the README, the GPU is an RTX 4090):
    cd ~/.cache/paper/voxelpose && uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
    uv pip install --python .venv/bin/python gdown numpy==1.26.4 opencv-python-headless==4.10.0.84 scipy json_tricks easydict pyyaml tqdm matplotlib tensorboardX
    git clone --depth 1 https://github.com/AlvinYH/Faster-VoxelPose.git repo
    gdown 'https://drive.google.com/uc?id=1ETtd2isq11oiqqkEPfCQaOSmtU0MO9kH' -O weights/jln64_panoptic.pth.tar
    gdown 'https://drive.google.com/uc?id=1Qlt_S5BoJcUIyXO5s6FEvVJ_ucQ1yN_L' -O weights/pose_resnet50_panoptic.pth.tar

Run (VOXELPOSE_DIR overrides ~/.cache/paper/voxelpose):
    ~/.cache/paper/voxelpose/.venv/bin/python bench/paper/methods/voxelpose.py <scene> --net images --kind 2d [--cameras h03+h12+h23] [--max-ticks N]

Input: the images, not 2D detections: this method makes its own 2D heatmaps with its backbone. The frames are the ones the
detectors read (detect.py Reader for the videos; the same cache and NAS jpg for the Kinect frames), so they are the same
pixels as for the other methods. A tick where frames.json has no frame for some camera (-1, Kinect) uses the other cameras
of that tick: the model then has fewer views (its sampling grid is keyed by the camera subset, see below). A frame that
cannot be read is NOT a missing view: the run stops with an error (a NAS read failure made a first run drop two HD views
silently, found and fixed). The label of the result is the list asked with --cameras, as for the other methods.

Conventions (the authors' own, checked, see the check below):
- World: their Panoptic world is the same axes as ours. Their loader (lib/dataset/panoptic.py) maps Panoptic's cm frame with
  M = [[1,0,0],[0,0,-1],[0,1,0]], and common.Scene does the same with PAN2BENCH (metres, z up): both are (x, z, -y).
  So their world in mm = our world in m x 1000, with the same axes. Their output is mm: the result is divided by 1000.
- Cameras: their R maps world -> camera (x_cam = R (X - T)) and T is the camera CENTRE, mm. From our E (camera -> world,
  metres): R = E[:3,:3]^T and T = 1000 * E[:3,3]. K as given (pixels of the 1920x1080 image), distortion from frames.json
  'dist' (OpenCV order k1, k2, p1, p2, k3), as their loader does (k = dist[[0,1,4]], p = dist[[2,3]]): the model projects with
  the lens model, and the images are NOT undistorted, as in training.
- Image: the authors resize the images in preprocess.py with the warp get_affine_transform(c = (960, 540), scale =
  get_scale((1920,1080), (960,512)), rot 0) to 960 x 512, RGB, ToTensor and ImageNet normalisation. The same warp is passed to
  the model as resize_transform, so it maps the projected voxels into the resized image.
- Search space: the authors' SPACE_SIZE 8000 x 8000 x 2000 mm, centred at SPACE_CENTER (0, -500, 800) mm, 80 x 80 x 20 voxels
  (config configs/panoptic/jln64.yaml). Taken as they are: it is the studio of the Panoptic dataset, not the ground truth.
- Persons: the authors' CAPTURE_SPEC.MIN_SCORE = 0.3 on the centre confidence, MAX_PEOPLE = 10. The model does not track: id -1.
- Joints: the 15 Panoptic joints of the model (neck, nose, mid-hip, shoulders, elbows, wrists, hips, knees, ankles), mapped to
  common.JOINTS (left/right as the authors' l-/r-): PANOPTIC_OF_OURS below. The neck and the head are not scored.
- Each tick is independent: the model has no memory (a new segment has no effect on it).
- Time: the backbone and the model (torch.cuda.synchronize around them), one process, batch 1, fp32. Not the image decoding
  and the warp, which every method has to pay for its input.
- Memory: the peak is printed at the end of each run (the GPU is shared with a llama-server: about 5 GB are free).
- The model's sampling grid is cached by a key: the scene and the camera subset of the tick. Each subset has its own key, so
  a subset never reuses the grid of another one.

Changes to the authors' code: none. The clone is used as it is, with torch 2.7 (the README asks for 1.12): no patch was
needed, and the weights load strictly (only BatchNorm/grid buffers may be missing, as checked in load_model).

Parameters: all the authors' (the model's config and its weights). Nothing is chosen on our data. The only choices are the
ones of the mapping above (which the authors' code also makes) and the label of the result.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                    # bench/paper: common, detect, prefetch
import common as C  # noqa: E402

VP = os.path.expanduser(os.environ.get('VOXELPOSE_DIR', '~/.cache/paper/voxelpose'))
REPO, WEIGHTS = os.path.join(VP, 'repo'), os.path.join(VP, 'weights')
CONFIG = os.path.join(REPO, 'configs/panoptic/jln64.yaml')
MODEL_FILE = os.path.join(WEIGHTS, 'jln64_panoptic.pth.tar')
BACKBONE_FILE = os.path.join(WEIGHTS, 'pose_resnet50_panoptic.pth.tar')
NAME, NET, KIND = 'voxelpose', 'images', '2d'
PANOPTIC_OF_OURS = [3, 9, 4, 10, 5, 11, 6, 12, 7, 13, 8, 14]  # common.JOINTS in the 15 Panoptic joints of the model
MM = 1000.0                                                  # their world is mm, ours metres
ORI_SIZE = (1920, 1080)                                      # ORI_IMAGE_SIZE of the authors, the Panoptic frames
IMAGE_SIZE = (960, 512)                                      # IMAGE_SIZE of the authors
DEVICE = 'cuda:0'

_model = None


def load_model():
    """The authors' model and backbone, in eval mode, on the GPU. Loaded once per process."""
    global _model
    if _model is not None:
        return _model
    import torch
    sys.path.insert(0, os.path.join(REPO, 'lib'))              # their packages: core, models, utils
    from core.config import config, update_config
    update_config(CONFIG)
    config.DEVICE = DEVICE
    config.CUDNN.BENCHMARK = True
    import models.faster_voxelpose as FV
    import models.resnet as R
    backbone = R.get(config)
    backbone.load_state_dict(torch.load(BACKBONE_FILE, weights_only=True, map_location='cpu'))
    model = FV.get(config)
    state = torch.load(MODEL_FILE, weights_only=True, map_location='cpu')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.endswith(('.grid', 'running_mean', 'running_var', 'num_batches_tracked')) for k in missing):
        raise RuntimeError('the weights do not fit the model: missing %s, unexpected %s' % (missing[:5], unexpected[:5]))
    backbone, model = backbone.to(DEVICE).eval(), model.to(DEVICE).eval()
    _model = (config, backbone, model)
    return _model


def vp_camera(scene, c, dist):
    """The camera dict of their loader, from ours (see the header)."""
    d = np.zeros(5) if dist is None else np.asarray(dist, float).ravel()
    K = scene.K[c]
    return {'R': scene.E[c, :3, :3].T.copy(), 'T': (MM * scene.E[c, :3, 3]).reshape(3, 1),
            'fx': K[0, 0], 'fy': K[1, 1], 'cx': K[0, 2], 'cy': K[1, 2],
            'k': d[[0, 1, 4]].reshape(3, 1), 'p': d[[2, 3]].reshape(2, 1)}


def resize_transform():
    """The warp of preprocess.py (their get_resize_transform), as a 2 x 3 matrix. Needs load_model() first (their lib path)."""
    from utils.transforms import get_affine_transform, get_scale
    c = np.array([ORI_SIZE[0] / 2.0, ORI_SIZE[1] / 2.0])
    return get_affine_transform(c, get_scale(ORI_SIZE, IMAGE_SIZE), 0, IMAGE_SIZE)


def frames_of(scene, spec, cam):
    """(tick, BGR image) of one camera, in tick order, from the same sources as detect.py (Reader for the videos)."""
    if spec['kind'] == 'video':
        from detect import Reader
        for t, im, _ in Reader(scene, spec, cam):
            yield t, im
        return
    if spec['kind'] != 'kinect':
        raise ValueError('frames of kind %s are not read here' % spec['kind'])
    from prefetch import CACHE
    root, node = spec['source'][cam]
    frame = np.array(spec['frame'])[:, cam]
    for t in np.flatnonzero(frame >= 0):                     # the same local file and NAS path as detect.py's Reader
        i = int(frame[t])
        local = '%s/%s/%d/%d' % (CACHE, scene.name, node, i)
        im = cv2.imread(local + '.jpg') if os.path.exists(local + '.depth') else None
        if im is None:
            im = cv2.imread('%s/kinectImgs/50_%02d/50_%02d_%08d.jpg' % (root, node, node, i + 1))
        if im is not None:
            yield int(t), im


class Feed:
    """The images of one camera, asked tick by tick: None where the camera has no image at that tick."""

    def __init__(self, it):
        self.it, self.head = iter(it), None
        self.head = next(self.it, None)

    def take(self, t):
        while self.head is not None and self.head[0] < t:
            self.head = next(self.it, None)
        if self.head is not None and self.head[0] == t:
            im = self.head[1]
            self.head = next(self.it, None)
            return im
        return None


def to_input(im, trans):
    """The authors' test input: the warp of preprocess.py, RGB, [0, 1], ImageNet normalisation."""
    x = cv2.warpAffine(im, trans, IMAGE_SIZE, flags=cv2.INTER_LINEAR)
    return x[:, :, ::-1]


def run(scene, cams, max_ticks):
    import torch
    config, backbone, model = load_model()
    trans = resize_transform()
    rt = torch.as_tensor(trans, dtype=torch.float, device=DEVICE)
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    spec = json.load(open(os.path.join(scene.root, 'frames.json')))
    assert tuple(scene.size[0]) == ORI_SIZE, 'the authors work at 1920 x 1080'
    feeds = {c: Feed(frames_of(scene, spec, c)) for c in cams}
    frame = np.array(spec['frame'])
    cameras, T = {}, len(scene) if max_ticks is None else min(max_ticks, len(scene))
    expected = {c: int((frame[:T, c] >= 0).sum()) for c in cams}
    delivered = dict.fromkeys(cams, 0)
    out, seconds, missing, views_used = [], 0.0, 0, []
    for t in range(T):
        images, used = [], []
        for c in cams:
            if frame[t, c] < 0:
                continue
            im = feeds[c].take(t)
            if im is not None:
                images.append(to_input(im, trans))
                used.append(c)
                delivered[c] += 1
        if len(used) < sum(frame[t, c] >= 0 for c in cams):
            missing += 1
        views_used.append(len(used))
        if not used:
            out.append([])
            continue
        key = '%s|%s' % (scene.name, '+'.join(scene.cameras[c] for c in used))
        if key not in cameras:
            cameras[key] = [vp_camera(scene, c, spec['dist'][c]) for c in used]
        x = torch.as_tensor(np.stack(images), device=DEVICE).permute(0, 3, 1, 2).float().div(255.0)
        x = ((x - mean) / std).unsqueeze(0)                  # 1 x views x 3 x 512 x 960
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            fused, _, _, _, _ = model(backbone=backbone, views=x, meta={'seq': [key]}, cameras=cameras,
                                      resize_transform=rt)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - t0
        fused = fused[0].float().cpu().numpy()               # max people x 15 joints x (x, y, z, valid, score), mm
        ok = np.flatnonzero(fused[:, 0, 3] >= 0)             # the authors' rule (evaluate(): pred[:, 0, 3] >= 0)
        out.append([(-1, fused[i, PANOPTIC_OF_OURS, :3] / MM) for i in ok])
        if t == 0 or (t + 1) % 100 == 0:
            print('tick %d/%d: %d views, %d people, %.1f ms/tick so far' % (
                t + 1, T, len(used), len(ok), 1000 * seconds / (t + 1)), flush=True)
    # A video that cannot be read (NAS hiccup: detect.Reader prints "video ends at") ends its feed early: those views would
    # silently go missing. Every frame that the table promises must have been read, or the run is void.
    short = {scene.cameras[c]: (delivered[c], expected[c]) for c in cams if delivered[c] != expected[c]}
    if short:
        raise RuntimeError('frames not read, run void (camera: read/expected): %s' % short)
    print('peak GPU memory %.0f MiB (torch allocated)' % (torch.cuda.max_memory_allocated() / 2 ** 20), flush=True)
    return out, seconds, T, missing, views_used


def main():
    ap = argparse.ArgumentParser(description='Faster VoxelPose (authors\' weights, no training) on the scene images')
    ap.add_argument('scene')
    ap.add_argument('--net', required=True, choices=[NET])
    ap.add_argument('--kind', default='2d', choices=['2d', '3d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--max-ticks', type=int, default=None)
    a = ap.parse_args()
    if a.kind != '2d':
        sys.exit('voxelpose: it works on the images, not on %s (use --kind 2d --net images)' % a.kind)
    scene = C.Scene(a.scene)
    cams = scene.camera_subset(a.cameras)
    frames, seconds, T, missing, views_used = run(scene, cams, a.max_ticks)
    label = a.cameras if a.max_ticks is None else '%s_t%d' % (a.cameras, a.max_ticks)
    C.save_result(a.scene, NAME, NET, KIND, label, frames, seconds)
    print('%s %s %s cameras=%s ticks=%d time=%.2f s (%.1f ms/tick) ticks with a missing view=%d, views mean %.2f -> %s' % (
        NAME, a.scene, NET, a.cameras, T, seconds, 1000 * seconds / max(T, 1), missing,
        float(np.mean(views_used)) if views_used else 0.0, C.result_path(a.scene, NAME, NET, KIND, label)))


if __name__ == '__main__':
    main()
