"""Recordings of the Vicon and Panoptic benches with other pose networks: same frames, cameras, depth and ground truth
as the edge-node recordings (kN_new, RTMPose-s), only the network changes.

    C=~/.cache/bench_estimators                       # packages and weights, outside the repo
    uv pip install --python ~/collaborice_ws/.venv/bin/python --target $C/site --no-deps \
        ultralytics==8.4.254 transformers==5.27.1 tokenizers==0.23.3 regex typer
    PYTHONPATH=$C/site ~/collaborice_ws/.venv/bin/python bench/make_estimators.py panoptic [--nets yolo26s vitpose] \
        [--cams k6 k7]                                # GPU (about 1.5 GB), 4-7 minutes per Kinect; one read for all

    bench/panoptic_all.sh <label> yolo26s             # live, then --src yolo26s for bench/sweep.py (offline)

| net | what it is | depth |
|---|---|---|
| yolo26s | Ultralytics yolo26s-pose, one stage, COCO-17 (AGPL-3.0: fine for a bench, check before shipping it) | camera |
| vitpose | ViTPose-B simple, transformer, COCO-17, on the yolo26s person boxes | camera |
| multihmr | Multi-HMR 672-S, SMPL-X joints from the colour image alone, hidden joints included | guessed |

yolo26s and vitpose go through the edge node's own lifting (bevibe_edge/lifting.py) with its default parameters and, as
in the node, people without both hips are dropped. COCO-17 has no neck. Keypoint thresholds are the usual ones of each
network (0.5; 0.3 for ViTPose, whose scores are heatmap peaks), not tuned on the benches. Output: data/<cam>_<net>.json.gz
(Vicon: <cam>_s0_lift_<net>.json), old edge-node format; the cameras are those of <cam>_meta.json.
"""
import argparse
import collections
import concurrent.futures
import gzip
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'mqtt_maeve_cpp')
sys.path[:0] = [EDGE, os.path.join(EDGE, 'tool')]
CACHE = os.path.expanduser('~/.cache/bench_estimators')
HSE = os.path.expanduser('~/collaborice_ws/src/human_smplx_estimator')
PANOPTIC = os.path.expanduser('~/nas/dataset/panoptic-toolbox')
VICON = os.path.expanduser('~/nas/BEFINE/validation_04_02_2022')

from bevibe_edge.calibration import FrameTransform, load_extrinsics  # noqa: E402
from bevibe_edge.config import Config  # noqa: E402
from bevibe_edge.lifting import lift  # noqa: E402
from bevibe_edge.payload import PersonEstimate, legacy_message  # noqa: E402
from bevibe_edge.skeleton import HALPE26, KP  # noqa: E402

CFG = Config()
HIPS = [KP['left_hip'], KP['right_hip']]


def open_source(bench, cam):
    """-> frame source, number of frames, camera->world transform."""
    if bench == 'vicon':
        from bevibe_edge.sources.folder import FolderSource
        c = Config().camera
        c.type, c.source = 'folder', '%s/images/%s' % (VICON, cam)
        src = FolderSource(c)
        return src, len(src.index), load_extrinsics('%s/%s/extrinsics_final.txt' % (VICON, cam))
    from panoptic import PanopticKinectSource
    title = open(os.path.join(HERE, bench, 'data', 'README.md')).readline()       # sequence and HD range of the bench
    seq, a, b = re.search(r'`(\w+)`, HD frames (\d+)-(\d+)', title).groups()
    src = PanopticKinectSource(os.path.join(PANOPTIC, seq), int(cam[1:]), (int(a), int(b)))
    return src, len(src.frames), src.seq.extrinsics(int(cam[1:]))


_SRC = {}


def read(bench, cam, i):
    """Runs in the reader processes."""
    if (bench, cam) not in _SRC:
        _SRC[bench, cam] = open_source(bench, cam)[0]
    src = _SRC[bench, cam]
    src.pos = i
    f = src.read()
    return None if f is None or src.pos != i + 1 else f


def ahead(pool, bench, cam, n, window=32):
    """Frames in order, read by the pool a bounded number ahead."""
    todo, i = collections.deque(), 0
    while todo or i < n:
        while i < n and len(todo) < window:
            todo.append(pool.submit(read, bench, cam, i))
            i += 1
        yield todo.popleft().result()


def person(score, xyz=None, conf=None, joints=None):
    return PersonEstimate(track_id=0, score=float(score), rotvec=None, pelvis=None, betas=None, expression=None,
                          joints=joints, keypoints=None if xyz is None else np.c_[xyz, conf])


def lifted(kp, conf, scores, frame, thresh):
    """COCO-17 pixels -> people, as estimator_kp.process does (COCO-17 is the start of Halpe26)."""
    n = len(kp)
    if not n:
        return []
    kp2d, sc = np.zeros((n, len(HALPE26), 2)), np.zeros((n, len(HALPE26)))
    kp2d[:, :17], sc[:, :17] = kp, conf
    p = CFG.pipeline
    xyz, valid = lift(kp2d, sc, frame.depth_mm, frame.K, thresh, p.depth_window, p.depth_band, p.surface_offset)
    return [person(scores[i], xyz[i], sc[i] * valid[i]) for i in range(n) if valid[i, HIPS].all()]


class Yolo:
    def __init__(self):
        os.environ['YOLO_CONFIG_DIR'] = os.path.join(CACHE, 'cfg')
        os.makedirs(os.environ['YOLO_CONFIG_DIR'], exist_ok=True)
        from ultralytics import YOLO, settings
        settings.update({'sync': False})                                          # no usage statistics
        self.model = YOLO(os.path.join(CACHE, 'yolo26s-pose.pt'))
        self.last = None

    def detect(self, frame):
        if self.last is None or self.last[0] is not frame:
            r = self.model.predict(frame.bgr, conf=CFG.model.det_thresh, max_det=CFG.model.max_people, classes=[0],
                                   device=0, verbose=False)[0]
            self.last = (frame, r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                         r.keypoints.xy.cpu().numpy(), r.keypoints.conf)
        return self.last[1:]

    def __call__(self, frame):
        boxes, scores, kp, conf = self.detect(frame)
        return lifted(kp, conf.cpu().numpy(), scores, frame, 0.5) if len(boxes) else []


class VitPose:
    NAME = 'usyd-community/vitpose-base-simple'

    def __init__(self, yolo):
        import torch
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        self.torch, self.yolo = torch, yolo
        self.proc = AutoProcessor.from_pretrained(self.NAME)
        self.model = VitPoseForPoseEstimation.from_pretrained(self.NAME, dtype=torch.float16,
                                                                 use_kernels=False).cuda().eval()

    def __call__(self, frame):
        boxes, scores, _, _ = self.yolo.detect(frame)
        if not len(boxes):
            return []
        xywh = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]
        x = self.proc(frame.bgr[:, :, ::-1].copy(), boxes=[xywh], return_tensors='pt')
        with self.torch.no_grad():
            out = self.model(pixel_values=x['pixel_values'].cuda().half())
        out.heatmaps = out.heatmaps.float().cpu()
        r = self.proc.post_process_pose_estimation(out, boxes=[xywh])[0]
        return lifted(np.stack([p['keypoints'].numpy() for p in r]), np.stack([p['scores'].numpy() for p in r]),
                      scores, frame, 0.3)


class MultiHmr:
    def __init__(self):
        sys.path.insert(0, HSE)
        cwd = os.getcwd()
        from human_smplx_estimator.multihmr_wrapper import MultiHMRRunner
        self.runner = MultiHMRRunner('multiHMR_672_S')
        os.chdir(cwd)

    def __call__(self, frame):
        return [person(h['score'], joints=h['j3d']) for h in self.runner.infer(frame.bgr, frame.K)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bench', help='vicon, panoptic or panoptic_<sequence>')
    ap.add_argument('--nets', nargs='+', default=['yolo26s', 'vitpose', 'multihmr'],
                    choices=['yolo26s', 'vitpose', 'multihmr'])
    ap.add_argument('--cams', nargs='+')
    ap.add_argument('--limit', type=int, help='first frames only, written as <cam>_<net>-test')
    args = ap.parse_args()
    cams = args.cams or open(os.path.join(HERE, args.bench, 'cfg', 'cameras')).read().split()
    pool = concurrent.futures.ProcessPoolExecutor(5)
    list(pool.map(abs, range(5)))                                                 # fork before CUDA starts
    nets = {}
    yolo = Yolo() if {'yolo26s', 'vitpose'} & set(args.nets) else None
    for n in args.nets:
        nets[n] = yolo if n == 'yolo26s' else VitPose(yolo) if n == 'vitpose' else MultiHmr()
    names = []
    if 'multihmr' in nets:
        from smplx.joint_names import JOINT_NAMES
        names = JOINT_NAMES[:127]
    for cam in cams:
        _, total, extr = open_source(args.bench, cam)
        tf, total = FrameTransform(extr), min(total, args.limit or total)
        out, spent, t0, skipped = {n: [] for n in nets}, dict.fromkeys(nets, 0.0), time.time(), 0
        for f in ahead(pool, args.bench, cam, total):
            if f is None:
                skipped += 1
                continue
            for n, net in nets.items():
                t = time.time()
                people = net(f)
                spent[n] += time.time() - t
                out[n].append(legacy_message(f.frame_id, f.timestamp_ns, f.timestamp_ns, people, tf, HALPE26, names))
        for n, msgs in out.items():
            tag = n + ('-test' if args.limit else '')
            name = '%s_s0_lift_%s.json' % (cam, tag) if args.bench == 'vicon' else '%s_%s.json.gz' % (cam, tag)
            with (gzip.open if name.endswith('gz') else open)(os.path.join(HERE, args.bench, 'data', name), 'wt') as h:
                json.dump(msgs, h, separators=(',', ':'))
            print('%s %s %s: %d frames, %.2f people per frame, %.0f ms' % (
                args.bench, cam, n, len(msgs), np.mean([len(m['continuousState']) for m in msgs]),
                1000 * spent[n] / max(len(msgs), 1)))
        print('  %.0f s, %d frames skipped' % (time.time() - t0, skipped), flush=True)


if __name__ == '__main__':
    main()
