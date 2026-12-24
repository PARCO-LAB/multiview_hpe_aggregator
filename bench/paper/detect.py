"""Detections of the comparison: 2D points of every camera on its own, for each network, and 3D where they exist.

    C=~/.cache/bench_estimators          # packages and weights, see bench/make_estimators.py; yolo26n/x download by themselves
    PYTHONPATH=$C/site ~/collaborice_ws/.venv/bin/python bench/paper/detect.py <scene> [<scene> ...] [--nets ...] [--part k/n]

Every frame is read once for all the networks. Networks and thresholds as in bench/make_estimators.py:

- yolo26n, yolo26x (Ultralytics yolo26*-pose): people over the threshold of the edge node, points seen over 0.5;
- vitpose (ViTPose-B simple) on the boxes of yolo26x, points seen over 0.3;
- multihmr (Multi-HMR 672-S): 3D from the colour image, its depth is guessed. 2D: the projection of the same joints,
  confidence 1 (it always gives all of them, hidden ones included).

3D of YOLO and ViTPose only with a depth camera (Kinect), lifted as the edge node does. The pixels written are corrected
for the lens distortion. --part splits the cameras among processes; the parts are joined by the last one to finish.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import common as C  # noqa: E402
from prefetch import CACHE  # noqa: E402

cv2.setNumThreads(1)
BATCH = int(os.environ.get('BATCH', 16))       # images at a time: fewer if the GPU is shared
SMPLX = {'nose': 'nose', 'left_eye': 'left_eye', 'right_eye': 'right_eye', 'left_ear': 'left_ear', 'right_ear': 'right_ear'}


class Reader:
    """Frames of one camera, in the order of the ticks: (tick, image, depth or None). One thread reads ahead."""

    def __init__(self, scene, spec, cam):
        self.spec, self.cam, self.kind = spec, cam, spec['kind']
        self.frame = np.array(spec['frame'])[:, cam]
        self.segment, self.name = scene.segment, scene.name

    def __iter__(self):
        if self.kind == 'images':
            src, names = self.spec['source'][self.cam], self.spec['names'][self.cam]
            with ThreadPoolExecutor(6) as pool:
                for lo in range(0, len(self.frame), 48):
                    k = [t for t in range(lo, min(lo + 48, len(self.frame))) if self.frame[t] >= 0]
                    yield from ((t, im, None) for t, im in zip(k, pool.map(lambda t: cv2.imread(os.path.join(src, names[self.frame[t]])), k)))
        elif self.kind == 'kinect':
            from panoptic import DEPTH_H, DEPTH_W, PanopticKinectSource, register_depth
            root, node = self.spec['source'][self.cam]
            s = PanopticKinectSource(root, node)
            when = dict(zip((int(i) for i, _ in s.frames), (t for _, t in s.frames)))
            valid = np.flatnonzero(s.depth_t > 0)

            def load(t):
                i = int(self.frame[t])
                local = '%s/%s/%d/%d' % (CACHE, self.name, node, i)          # see prefetch.py
                if os.path.exists(local + '.depth'):
                    im, raw = cv2.imread(local + '.jpg'), np.fromfile(local + '.depth', np.uint16)
                else:
                    im = cv2.imread('%s/kinectImgs/50_%02d/50_%02d_%08d.jpg' % (s.seq.root, node, node, i + 1))
                    j = valid[np.argmin(np.abs(s.depth_t[valid] - when[i]))]
                    raw = np.fromfile(s.depth_file, np.uint16, DEPTH_W * DEPTH_H, offset=int(s.depth_i[j]) * DEPTH_W * DEPTH_H * 2)
                ok = im is not None and raw.size == DEPTH_W * DEPTH_H
                return t, im, register_depth(raw.reshape(DEPTH_H, DEPTH_W), s.s, im.shape[:2]) if ok else None
            with ThreadPoolExecutor(6) as pool:
                ticks = np.flatnonzero(self.frame >= 0)
                for lo in range(0, len(ticks), 24):
                    yield from (x for x in pool.map(load, ticks[lo:lo + 24]) if x[1] is not None)
        else:
            start = self.spec.get('segment_start', [0])
            for k in range(len(start)):
                path = self.spec['source'][k][self.cam] if self.kind == 'videos' else self.spec['source'][self.cam]
                ticks = np.flatnonzero(self.segment == k) if self.kind == 'videos' else np.arange(len(self.frame))
                yield from self.video(path, ticks)

    def video(self, path, ticks):
        v, pos = cv2.VideoCapture(path), 0
        ticks = [t for t in ticks if self.frame[t] >= 0]
        first = self.frame[ticks[0]] if ticks else 0
        if first > 400:                                      # far: seek to a key frame, then check where we are
            v.set(cv2.CAP_PROP_POS_FRAMES, int(first) - 100)
            pos = int(v.get(cv2.CAP_PROP_POS_FRAMES))
        for t in ticks:
            while pos < self.frame[t]:
                if not v.grab():
                    print('video ends at', pos, path, flush=True)
                    return
                pos += 1
            ok, im = v.read()
            pos += 1
            if not ok:
                print('video ends at', pos, path, flush=True)
                return
            yield t, im, None


def batches(it, n):
    b = []
    for x in it:
        b.append(x)
        if len(b) == n:
            yield b
            b = []
    if b:
        yield b


class Networks:
    def __init__(self, names):
        import torch
        import make_estimators as E
        self.names, self.torch, self.E = names, torch, E
        os.environ['YOLO_CONFIG_DIR'] = os.path.join(E.CACHE, 'cfg')
        from ultralytics import YOLO, settings
        settings.update({'sync': False})
        cwd = os.getcwd()
        os.chdir(E.CACHE)                                    # the weights are downloaded here
        self.yolo = {n: YOLO(n + '-pose.pt') for n in ('yolo26n', 'yolo26x') if n in names or (n == 'yolo26x' and 'vitpose' in names)}
        os.chdir(cwd)
        if 'vitpose' in names:
            self.vit = E.VitPose(None)
            import transformers.models.vitpose.image_processing_vitpose as I
            # Their scipy version of the warp imitates this one, which is 10 times faster
            I.scipy_warp_affine = lambda src, M, size: cv2.warpAffine(src, M, (size[1], size[0]), flags=cv2.INTER_LINEAR)
        if 'multihmr' in names:
            self.hmr = E.MultiHmr().runner
            from smplx.joint_names import JOINT_NAMES
            self.index = [JOINT_NAMES.index(SMPLX.get(j, j)) for j in C.COCO]
        self.spent = dict.fromkeys(names, 0.)

    def __call__(self, images, K):
        """-> {net: per image [(score, 17 x 2 pixels, 17 confidences, 17 x 3 camera frame or None)]}"""
        out = {}
        for n, model in self.yolo.items():
            t = time.time()
            r = model.predict(images, conf=self.E.CFG.model.det_thresh, max_det=self.E.CFG.model.max_people, classes=[0], device=0,
                              verbose=False)
            out[n] = [[(float(s), k, c, None) for s, k, c in zip(x.boxes.conf.cpu().numpy(), x.keypoints.xy.cpu().numpy(),
                                                                x.keypoints.conf.cpu().numpy())] if len(x.boxes) else [] for x in r]
            boxes = [x.boxes.xyxy.cpu().numpy() for x in r]
            if n in self.spent:
                self.spent[n] += time.time() - t
        if 'vitpose' in self.names:
            t = time.time()
            out['vitpose'] = self.vitpose(images, boxes, [[p[0] for p in x] for x in out['yolo26x']])
            self.spent['vitpose'] += time.time() - t
        if 'multihmr' in self.names:
            t = time.time()
            out['multihmr'] = self.multihmr(images, K)
            self.spent['multihmr'] += time.time() - t
        return {n: out[n] for n in self.names}

    def vitpose(self, images, boxes, scores):
        torch, some = self.torch, [i for i, b in enumerate(boxes) if len(b)]
        out = [[] for _ in images]
        if not some:
            return out
        xywh = [np.c_[boxes[i][:, :2], boxes[i][:, 2:] - boxes[i][:, :2]] for i in some]
        x = self.vit.proc([images[i][:, :, ::-1].copy() for i in some], boxes=xywh, return_tensors='pt')
        with torch.no_grad():
            y = self.vit.model(pixel_values=x['pixel_values'].cuda().half())
        y.heatmaps = y.heatmaps.float().cpu()
        for i, r in zip(some, self.vit.proc.post_process_pose_estimation(y, boxes=xywh)):
            out[i] = [(s, p['keypoints'].numpy(), p['scores'].numpy(), None) for s, p in zip(scores[i], r)]
        return out

    def multihmr(self, images, K):
        """MultiHMRRunner.infer on several images at once: the model takes them, but does not say whose each person is."""
        torch, x, model, found = self.torch, [self.hmr.preprocess(im, K) for im in images], self.hmr.model, []
        detection = type(model).detection
        model.detection = lambda *a, **k: found.append(detection(model, *a, **k)) or found[-1]
        with torch.no_grad(), torch.autocast('cuda', enabled=True):
            people = model(torch.cat([a for a, _ in x]), is_training=False, nms_kernel_size=3, det_thresh=0.3, K=torch.cat([b for _, b in x]))
        out = [[] for _ in images]
        if people:
            j = torch.stack([h['j3d'] for h in people]).float().cpu().numpy().astype(float)[:, self.index]
            score = torch.stack([h['scores'].reshape(()) for h in people]).float().cpu().numpy()
            for i, s, q in zip(found[0][2][0].cpu().numpy(), score, j):
                out[i].append((float(s), (q @ K.T)[:, :2] / q[:, 2:], np.ones(17), q))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--nets', nargs='+', default=C.NETS, choices=C.NETS)
    ap.add_argument('--part', default='0/1')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    part, parts = map(int, a.part.split('/'))
    nets = Networks(a.nets)
    for name in a.scenes:
        scene = C.Scene(name)
        spec = json.load(open(os.path.join(scene.root, 'frames.json')))
        folder = os.path.join(scene.root, 'parts')
        os.makedirs(folder, exist_ok=True)
        for cam in range(part, len(scene.cameras), parts):
            done = [os.path.exists('%s/%s_%d.npz' % (folder, n, cam)) for n in a.nets]
            if all(done) and not a.limit:
                continue
            K, E, dist = scene.K[cam], scene.E[cam], spec['dist'][cam]
            rows, start, count = {n: [] for n in a.nets}, time.time(), 0
            nets.spent = dict.fromkeys(nets.names, 0.)
            for block in batches(Reader(scene, spec, cam), BATCH):
                # Multi-HMR and the lifting want the K of the image, distorted or not
                for n, people in nets([b[1] for b in block], K).items():
                    for (tick, _, depth), persons in zip(block, people):
                        for s, uv, conf, xyz in persons:
                            seen = C.SEEN.get(n, 0.5)
                            if xyz is None and depth is not None:
                                kp2, sc = np.zeros((1, len(nets.E.HALPE26), 2)), np.zeros((1, len(nets.E.HALPE26)))
                                kp2[0, :17], sc[0, :17], p = uv, conf, nets.E.CFG.pipeline
                                X, valid = nets.E.lift(kp2, sc, depth, K, seen, p.depth_window, p.depth_band, p.surface_offset)
                                xyz = np.where(valid[0, :17, None], X[0, :17], np.nan) if valid[0, nets.E.HIPS].all() else None
                            u = np.asarray(uv, float)
                            if dist is not None and n != 'multihmr':
                                u = cv2.undistortPoints(u.reshape(-1, 1, 2), K, np.asarray(dist, float), P=K).reshape(-1, 2)
                            rows[n].append((tick, s, np.c_[u, conf], np.full((17, 3), np.nan) if xyz is None else xyz @ E[:3, :3].T + E[:3, 3]))
                count += len(block)
                if a.limit and count >= a.limit:
                    break
            for n, r in rows.items():
                path = '%s/%s_%d%s.npz' % (folder, n, cam, '_test' if a.limit else '')
                np.savez_compressed(path[:-4] + '.tmp.npz', tick=np.array([x[0] for x in r], np.int32), score=np.array([x[1] for x in r], np.float32),
                                    uv=np.array([x[2] for x in r], np.float32).reshape(-1, 17, 3), xyz=np.array([x[3] for x in r], np.float32).reshape(-1, 17, 3))
                os.replace(path[:-4] + '.tmp.npz', path)
            spent = time.time() - start
            print('%s %s: %d frames, %.0f s, %.1f fps |' % (name, scene.cameras[cam], count, spent, count / spent), ' '.join(
                '%s %.1f ms %.2f people' % (n, 1000 * nets.spent[n] / max(count, 1), len(rows[n]) / max(count, 1)) for n in a.nets), flush=True)
            if a.limit:
                return
        join(scene, a.nets)


def join(scene, nets):
    for n in nets:
        paths = ['%s/parts/%s_%d.npz' % (scene.root, n, c) for c in range(len(scene.cameras))]
        if not all(map(os.path.exists, paths)):
            continue
        d = [np.load(p) for p in paths]
        cam = np.concatenate([np.full(len(x['tick']), c) for c, x in enumerate(d)])
        tick, score, uv, xyz = (np.concatenate([x[k] for x in d]) for k in ('tick', 'score', 'uv', 'xyz'))
        order = np.lexsort((cam, tick))
        C.write_detections(scene.name, n, '2d', tick[order], cam[order], score[order], uv[order])
        ok = order[np.isfinite(xyz[order, :, 0]).any(1)]
        if len(ok):
            C.write_detections(scene.name, n, '3d', tick[ok], cam[ok], score[ok], xyz[ok])
        print(scene.name, n, 'joined', len(tick), 'people 2d', len(ok), '3d', flush=True)


if __name__ == '__main__':
    main()
