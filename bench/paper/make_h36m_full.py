"""Human3.6M, every take of S9 and S11, in the format of bench/paper (common.py): cameras, ticks, ground truth, frames.

    uv run --no-project --python 3.10 --with numpy==1.26.4 --with cdflib --with scipy --with pillow \
        python bench/paper/make_h36m_full.py [S9 S11] [--check [JPEG]]

No 2D detections here: detect.py makes them from frames.json (the videos are undistorted there with dist, then K alone).

- Ground truth: the world poses of MyPoseFeatures/D3_Positions (metres, z up), the 12 joints of common.JOINTS, one ruler
  every 4 frames of the 50 Hz mocap (12.5 Hz). One person (P = 1) per segment; joints the dataset does not give stay NaN.
- Cameras: 4 RGB cameras per subject. The intrinsics K and the distortion (OpenCV k1, k2, p1, p2, k3) are fitted on the
  camera-frame poses (D3_Positions_mono) against the projections in D2_Positions, over all takes of the subject: the
  dataset is generated with its official parameters, so the residual must fall under 0.1 px. The extrinsics E (camera ->
  world) are a rigid fit to D3_Positions, once per subject and camera (takes that do not fit are left out of this fit).
- Segments: one per take (the 30 takes of each subject), 2 s apart. A take is excluded (listed in scene.json 'excluded')
  when a camera has no data, a video is not on the NAS, a video does not decode, or its frame count differs by more than
  TOL_FRAMES (10) from the mocap. The ticks of a take are the mocap frames (the video frame index = mocap index).
- Suspect takes: the world poses, projected with E, do not match D2_Positions (median over joints, worst camera, above
  SUSPECT_PX). They stay in the scene and are listed in scene.json 'suspect' with their residual.
- scene.json (common.write_scene) plus 'calibration', 'suspect', 'suspect_px', 'excluded'.
- frames.json: {"kind": "videos", "cameras", "source": [[video per camera] per segment], "segment_start": [first tick of each
  segment], "frame": [T x C, index in the video of that segment], "dist": [per camera, OpenCV order]}.
  The videos are copies on local disk (LOCAL) of the NAS files; a copy already there with the same size is kept.
"""
import argparse
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cdflib
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

RAW = os.path.expanduser('~/nas/dataset/HUMAN3.6M')
LOCAL = '/mnt/esterno/paper/h36m'
CAMS = ['54138969', '55011271', '58860488', '60457274']
SUBJECTS = ['S9', 'S11']        # the default; the second test uses S6 and S8
STEP, MOCAP_HZ, GAP_MS = 4, 50, 2000                 # 12.5 Hz ticks, 2 s between takes
TOL = 2                                              # frames: the D3, mono and D2 streams of a take
TOL_FRAMES = 10                                      # frames: video vs mocap. The videos of cameras 55011271 and 58860488 are
                                                     # 3-8 frames longer than the mocap in every take, 54138969 and 60457274
                                                     # 0-2: systematic, accepted (the first frame is taken as common). 146+ in 5 takes: excluded
TICK_MS = 1000 * STEP / MOCAP_HZ
SUSPECT_PX = 2.0                                     # a take whose world poses miss D2 by more than this (median) is suspect
FIT_CLEAN_MM = 20.0                                  # takes whose world poses fit the camera frame worse than this are left out of E
# H36M 32-joint order (BVH: LeftArm = shoulder, LeftForeArm = elbow, LeftHand = wrist; checked by bone lengths and images)
H36M = {'left_shoulder': 17, 'right_shoulder': 25, 'left_elbow': 18, 'right_elbow': 26, 'left_wrist': 19, 'right_wrist': 27,
        'left_hip': 6, 'right_hip': 1, 'left_knee': 7, 'right_knee': 2, 'left_ankle': 8, 'right_ankle': 3}
JOINT_IDX = [H36M[j] for j in C.JOINTS]
BONES = [('left_shoulder', 'right_shoulder'), ('left_hip', 'right_hip'), ('left_shoulder', 'left_elbow'),
         ('left_elbow', 'left_wrist'), ('right_shoulder', 'right_elbow'), ('right_elbow', 'right_wrist'),
         ('left_hip', 'left_knee'), ('left_knee', 'left_ankle'), ('right_hip', 'right_knee'), ('right_knee', 'right_ankle'),
         ('left_shoulder', 'left_hip'), ('right_shoulder', 'right_hip')]


def scene_name(subject):
    return 'h36m_' + subject.lower()


def pose(kind, subject, name):
    """-> frames x 32 x k (k = 3 for the 3D, 2 for D2_Positions)."""
    a = np.asarray(cdflib.CDF(os.path.join(RAW, subject, 'MyPoseFeatures', kind, name + '.cdf')).varget('Pose'))
    return a.reshape(a.shape[-2], 32, -1).astype(float)


def takes_of(subject):
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(RAW, subject, 'MyPoseFeatures', 'D3_Positions', '*.cdf')))


def local_video(subject, take, cam):
    return os.path.join(LOCAL, subject, 'Videos', '%s.%s.mp4' % (take, cam))


def ensure_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return
    tmp = dst + '.part'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def video_info(path):
    s = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                   'stream=width,height,nb_frames,r_frame_rate,duration', '-of', 'json', path],
                                  capture_output=True, text=True, check=True).stdout)['streams'][0]
    num, den = (float(x) for x in s['r_frame_rate'].split('/'))
    frames = int(s['nb_frames']) if str(s.get('nb_frames', 'N/A')).isdigit() else round(float(s['duration']) * num / den)
    return {'width': int(s['width']), 'height': int(s['height']), 'frames': frames, 'fps': num / den}


def decodes(path):
    """Full decode with ffmpeg: a damaged file prints errors or fails."""
    p = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '2', '-i', path, '-map', '0:v:0', '-f', 'null', '-'],
                       capture_output=True, text=True)
    return p.returncode == 0 and not p.stderr.strip()


# ----------------- Geometry -----------------
def project(p, X, dist=None):
    """p = (fx, fy, cx, cy); X (..., 3) in the camera frame -> pixels (..., 2), OpenCV distortion model if dist is given."""
    fx, fy, cx, cy = p[:4]
    x, y = X[..., 0] / X[..., 2], X[..., 1] / X[..., 2]
    if dist is not None:
        k1, k2, p1, p2, k3 = dist
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        x, y = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * x + cx, fy * y + cy], -1)


def to_camera(E, w):
    """World (..., 3) -> camera frame, with E = camera -> world."""
    return (w - E[:3, 3]) @ E[:3, :3]


def rigid(c, w):
    """Least-squares E (camera -> world) with w ~ R c + t (Kabsch)."""
    mc, mw = c.mean(0), w.mean(0)
    u, _, vt = np.linalg.svd((c - mc).T @ (w - mw))
    R = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R, mw - R @ mc
    return E


def fit_intrinsics(M, U):
    """M: N x 3 camera-frame points (m), U: N x 2 pixels. -> (K, dist, stats of the distortion fit, stats of the pinhole fit)."""
    X = M / M[:, 2:]
    A, b = np.zeros((2 * len(M), 4)), np.zeros(2 * len(M))
    A[0::2, 0], A[0::2, 2], b[0::2] = X[:, 0], 1, U[:, 0]
    A[1::2, 1], A[1::2, 3], b[1::2] = X[:, 1], 1, U[:, 1]
    p0 = np.linalg.lstsq(A, b, rcond=None)[0]
    pin = np.linalg.norm(project(p0, M) - U, axis=-1)
    q = least_squares(lambda q: (project(q[:4], M, q[4:]) - U).ravel(), np.r_[p0, np.zeros(5)], loss='soft_l1', f_scale=0.5,
                      x_scale='jac').x
    res = np.linalg.norm(project(q[:4], M, q[4:]) - U, axis=-1)
    K = np.array([[q[0], 0, q[2]], [0, q[1], q[3]], [0, 0, 1.]])
    stat = lambda r: {'median': float(np.median(r)), 'p95': float(np.percentile(r, 95)), 'max': float(r.max())}   # noqa: E731
    return K, q[4:], stat(res), stat(pin)


def take_residual(E, K, dist, w, u):
    """Median pixel distance between the world poses projected with E and D2_Positions (NaN-safe)."""
    ok = np.isfinite(w).all(-1) & np.isfinite(u).all(-1)
    p = project(np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2]], to_camera(E, w), dist)
    return float(np.median(np.linalg.norm(p - u, axis=-1)[ok])) if ok.any() else float('nan')


# ----------------- Build -----------------
def load_takes(subject, takes):
    """-> {take: {'world': F x 32 x 3, 'mono': {cam: ...}, 'd2': {cam: ...}}} for the cameras with data."""
    data = {}
    for take in takes:
        d = {'world': pose('D3_Positions', subject, take) / 1000, 'mono': {}, 'd2': {}}
        for c in CAMS:
            if os.path.exists(os.path.join(RAW, subject, 'MyPoseFeatures', 'D3_Positions_mono', '%s.%s.cdf' % (take, c))) and \
                    os.path.exists(os.path.join(RAW, subject, 'MyPoseFeatures', 'D2_Positions', '%s.%s.cdf' % (take, c))):
                d['mono'][c] = pose('D3_Positions_mono', subject, take + '.' + c) / 1000
                d['d2'][c] = pose('D2_Positions', subject, take + '.' + c)
        data[take] = d
    return data


def build(subject, decode_cache):
    name = scene_name(subject)
    print('==', subject, '->', name, flush=True)
    takes = takes_of(subject)
    data = load_takes(subject, takes)
    excluded = {}

    # Intrinsics: camera frame against D2_Positions, every 10th frame of every take that has the camera
    K, dist, cal = {}, {}, {}
    for c in CAMS:
        ts = [t for t in takes if c in data[t]['mono']]
        M = np.concatenate([data[t]['mono'][c][::10].reshape(-1, 3) for t in ts])
        U = np.concatenate([data[t]['d2'][c][::10].reshape(-1, 2) for t in ts])
        ok = np.isfinite(U).all(-1) & np.isfinite(M).all(-1) & (M[:, 2] > 0.5)
        K[c], dist[c], dres, pres = fit_intrinsics(M[ok], U[ok])
        cal[c] = {'K': K[c].tolist(), 'dist': dist[c].tolist(), 'px_distortion': dres, 'px_pinhole': pres, 'takes': len(ts)}
        print('  cam %s intrinsics: fx %.2f fy %.2f cx %.2f cy %.2f dist %s | px distortion median %.4f p95 %.4f max %.3f'
              ' (pinhole median %.3f)' % (c, K[c][0, 0], K[c][1, 1], K[c][0, 2], K[c][1, 2], np.round(dist[c], 5),
                                          dres['median'], dres['p95'], dres['max'], pres['median']), flush=True)

    # Extrinsics: once per subject and camera; a first fit, then a refit without the takes that miss the camera frame
    E = {}
    for c in CAMS:
        ts = [t for t in takes if c in data[t]['mono']]
        fit = lambda sel: rigid(  # noqa: E731
            np.concatenate([data[t]['mono'][c][::10].reshape(-1, 3) for t in sel]),
            np.concatenate([data[t]['world'][::10].reshape(-1, 3) for t in sel]))
        E0 = fit(ts)
        miss = {}
        for t in ts:
            c_, w_ = data[t]['mono'][c], data[t]['world']
            miss[t] = 1000 * float(np.nanmedian(np.linalg.norm(to_camera(E0, w_) - c_, axis=-1)))
        clean = [t for t in ts if miss[t] < FIT_CLEAN_MM]
        E[c] = fit(clean)
        r = np.concatenate([np.linalg.norm(to_camera(E[c], data[t]['world']) - data[t]['mono'][c], axis=-1)[np.isfinite(
            data[t]['world']).all(-1)] for t in clean])
        cal[c]['E_residual_mm'] = 1000 * float(np.median(r))
        cal[c]['E_takes_used'] = len(clean)
        cal[c]['centre'] = np.round(E[c][:3, 3], 3).tolist()
        print('  cam %s extrinsics: fit on %d/%d takes, residual %.2f mm, centre %s' % (
            c, len(clean), len(ts), cal[c]['E_residual_mm'], cal[c]['centre']), flush=True)

    # Takes: data, copies of the videos, frame counts, decoding
    usable, candidates, info = [], [], {}
    for t in takes:
        d = data[t]
        if len(d['mono']) < len(CAMS):
            excluded[t] = 'camera data missing: ' + ','.join(c for c in CAMS if c not in d['mono'])
            continue
        n_mocap = [len(d['world'])] + [len(d['mono'][c]) for c in CAMS] + [len(d['d2'][c]) for c in CAMS]
        if max(n_mocap) - min(n_mocap) > TOL:
            excluded[t] = 'mocap streams differ: %s' % n_mocap
            continue
        bad = [c for c in CAMS if not os.path.exists(os.path.join(RAW, subject, 'Videos', '%s.%s.mp4' % (t, c)))]
        if bad:
            excluded[t] = 'video not on the NAS: ' + ','.join(bad)
            continue
        for c in CAMS:
            ensure_copy(os.path.join(RAW, subject, 'Videos', '%s.%s.mp4' % (t, c)), local_video(subject, t, c))
        vi = {c: video_info(local_video(subject, t, c)) for c in CAMS}
        diff = {c: vi[c]['frames'] - n_mocap[0] for c in CAMS}
        if max(abs(v) for v in diff.values()) > TOL_FRAMES:
            excluded[t] = 'video and mocap lengths differ (video - mocap, frames): %s' % diff
            continue
        n = min(n_mocap + [vi[c]['frames'] for c in CAMS])
        info[t] = {'n': n, 'video': vi, 'diff': diff}
        candidates.append(t)
    # Decoding (a damaged video fails): two ffmpeg at a time
    paths = [local_video(subject, t, c) for t in candidates for c in CAMS]
    todo = [p for p in paths if p not in decode_cache]
    with ThreadPoolExecutor(2) as pool:
        for p, ok in zip(todo, pool.map(decodes, todo)):
            decode_cache[p] = ok
    for t in candidates:
        broken = [c for c in CAMS if not decode_cache[local_video(subject, t, c)]]
        if broken:
            excluded[t] = 'video does not decode: cam ' + ','.join(broken)
            del info[t]
        else:
            usable.append(t)
    print('  usable takes: %d of %d; excluded: %s' % (len(usable), len(takes), excluded or 'none'), flush=True)
    if not usable:
        raise SystemExit('no usable take in ' + subject)

    # Diagnostic: world poses projected with E against D2_Positions, per take (worst camera)
    px, off = {}, {}
    for t in usable:
        w = data[t]['world']
        px[t] = max(take_residual(E[c], K[c], dist[c], w, data[t]['d2'][c]) for c in CAMS)
        off[t] = max(1000 * float(np.nanmean(np.linalg.norm(data[t]['mono'][c] - to_camera(E[c], w), axis=-1)))
                     for c in CAMS)
    suspect = {t: round(px[t], 3) for t in usable if px[t] > SUSPECT_PX}
    print('  per take, worst camera, world vs D2 (px): ' + ', '.join('%s %.2f' % (t, px[t]) for t in usable), flush=True)
    print('  suspect (> %.1f px): %s' % (SUSPECT_PX, suspect or 'none'), flush=True)

    # Ticks, segments and ground truth
    t_ms, segment, names, gt, frame, source, seg_start, size = [], [], [], [], [], [], [], {}
    start, tick = 0., 0
    for k, t in enumerate(usable):
        idx = np.arange(0, info[t]['n'], STEP)
        seg_start.append(tick)
        t_ms += list(start + TICK_MS * np.arange(len(idx)))
        start = t_ms[-1] + TICK_MS + GAP_MS
        segment += [k] * len(idx)
        names.append('%s_%s' % (subject, t.replace(' ', '_')))
        gt.append(data[t]['world'][idx][:, JOINT_IDX][:, None])                   # ticks x 1 x 12 x 3
        frame += [[int(i)] * len(CAMS) for i in idx]
        source.append([local_video(subject, t, c) for c in CAMS])
        for c in CAMS:
            size.setdefault(c, (info[t]['video'][c]['width'], info[t]['video'][c]['height']))
            assert size[c] == (info[t]['video'][c]['width'], info[t]['video'][c]['height']), (t, c)
        tick += len(idx)
    gt = np.concatenate(gt)
    nan_joints = int((~np.isfinite(gt).all(-1)).sum())
    assert np.isfinite(gt[np.isfinite(gt)]).all()
    print('  %d ticks in %d segments; ground truth joints NaN: %d of %d' % (len(t_ms), len(names), nan_joints, gt[..., 0].size),
          flush=True)

    cams = ['c' + c for c in CAMS]
    C.write_scene(name, 'h36m', cams, [K[c] for c in CAMS], [E[c] for c in CAMS], [size[c] for c in CAMS], t_ms, segment,
                  names, gt)
    path = os.path.join(C.DATA, name, 'scene.json')
    d = json.load(open(path))
    d.update(calibration=cal, suspect=sorted(suspect), suspect_px=suspect, excluded=excluded,
             takes_offset_mm={t: round(off[t], 1) for t in usable})
    json.dump(d, open(path, 'w'))
    json.dump({'kind': 'videos', 'cameras': cams, 'source': source, 'segment_start': seg_start, 'frame': frame,
               'dist': [dist[c].tolist() for c in CAMS]}, open(os.path.join(C.DATA, name, 'frames.json'), 'w'))
    print('  written', os.path.join(C.DATA, name), flush=True)
    return name


def first_takes(name):
    """Keeps the first take of each action only (15 of 30), in a scene already built."""
    root = os.path.join(C.DATA, name)
    s, f = (json.load(open(os.path.join(root, x))) for x in ('scene.json', 'frames.json'))
    gt, names = np.load(os.path.join(root, 'gt.npz'))['pose'], s['segment_names']
    action = [re.sub(r'_\d+$', '', n) for n in names]
    keep = [i for i in range(len(names)) if i == action.index(action[i])]
    ticks = np.flatnonzero(np.isin(s['segment'], keep))
    segment = np.searchsorted(keep, np.array(s['segment'])[ticks])
    s.update(t=[s['t'][i] for i in ticks], segment=segment.tolist(), segment_names=[names[i] for i in keep])
    f.update(source=[f['source'][i] for i in keep], frame=[f['frame'][i] for i in ticks],
             segment_start=[int(np.argmax(segment == i)) for i in range(len(keep))])
    json.dump(s, open(os.path.join(root, 'scene.json'), 'w'))
    json.dump(f, open(os.path.join(root, 'frames.json'), 'w'))
    np.savez_compressed(os.path.join(root, 'gt.npz'), pose=gt[ticks])
    print(name, len(ticks), 'ticks:', ' '.join(s['segment_names']), flush=True)


# ----------------- Check -----------------
def check(names, out, n=6, seed=0):
    """n random ticks of different segments, the ground truth projected on the videos, in one JPEG (for a person to look at)."""
    from PIL import Image, ImageDraw
    rnd = random.Random(seed)
    scenes = [C.Scene(s) for s in names]
    rows = []
    for k in range(n):
        sc = scenes[k % len(scenes)]
        seg = rnd.randrange(len(sc.segment_names))
        ticks = np.flatnonzero(sc.segment == seg)
        rows.append((sc, rnd.choice(ticks)))
    tiles = []
    tmp = os.path.join(C.DATA, '_check')
    os.makedirs(tmp, exist_ok=True)
    for sc, t in rows:
        seg = sc.segment[t]
        frames = json.load(open(os.path.join(C.DATA, sc.name, 'frames.json')))
        dist = frames['dist']
        local = t - frames['segment_start'][seg]
        ci = rnd.randrange(len(sc.cameras))
        video = frames['source'][seg][ci]
        frame = frames['frame'][t][ci]
        png = os.path.join(tmp, 'f.png')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', video, '-vf', r'select=eq(n\,%d)' % frame, '-vframes', '1', png],
                       check=True)
        im = Image.open(png).convert('RGB')
        g = sc.gt()[t, 0]                                                     # 12 x 3, world
        Ec = sc.E[ci]
        p = project(np.r_[sc.K[ci][0, 0], sc.K[ci][1, 1], sc.K[ci][0, 2], sc.K[ci][1, 2]], to_camera(Ec, g), np.array(dist[ci]))
        d = ImageDraw.Draw(im)
        for a, b in BONES:
            ia, ib = C.JOINTS.index(a), C.JOINTS.index(b)
            if np.isfinite(p[[ia, ib]]).all():
                d.line([tuple(p[ia]), tuple(p[ib])], fill=(0, 255, 0), width=3)
        for j, name_j in enumerate(C.JOINTS):
            if np.isfinite(p[j]).all():
                col = (60, 140, 255) if name_j.startswith('left') else (255, 70, 70)
                d.ellipse([p[j][0] - 5, p[j][1] - 5, p[j][0] + 5, p[j][1] + 5], fill=col, outline=(255, 255, 255))
        ok = np.isfinite(p).all(-1)
        x0, y0 = p[ok, 0].min(), p[ok, 1].min()
        x1, y1 = p[ok, 0].max(), p[ok, 1].max()
        m = 0.25 * max(x1 - x0, y1 - y0)
        box = (int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(im.width, x1 + m)), int(min(im.height, y1 + m)))
        crop = im.crop(box).resize((360, 360))
        ImageDraw.Draw(crop).text((6, 6), '%s t=%d cam=%s' % (sc.segment_names[seg], local, sc.cameras[ci]), fill=(255, 255, 0))
        tiles.append(crop)
    grid = Image.new('RGB', (360 * 3, 360 * ((len(tiles) + 2) // 3)))
    for i, tile in enumerate(tiles):
        grid.paste(tile, (360 * (i % 3), 360 * (i // 3)))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    grid.save(out, quality=92)
    print('check image:', out, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Human3.6M scenes h36m_s9, h36m_s11 (all takes, no detections)')
    ap.add_argument('subjects', nargs='*', help='S9, S11 (default: both)')
    ap.add_argument('--check', nargs='?', const=os.path.join(C.DATA, 'h36m_check.jpg'), default=None,
                    help='only the check image, of the scenes already built')
    ap.add_argument('--first-takes', action='store_true', help='of the scenes already built, keep the first take of each action')
    a = ap.parse_args()
    a.subjects = a.subjects or SUBJECTS
    assert set(a.subjects) <= {'S1', 'S5', 'S6', 'S7', 'S8', 'S9', 'S11'}, a.subjects
    if a.check:
        check([scene_name(s) for s in a.subjects], a.check)
    elif a.first_takes:
        for s in a.subjects:
            first_takes(scene_name(s))
    else:
        cache_path = os.path.join(C.DATA, 'h36m_decode.json')
        os.makedirs(C.DATA, exist_ok=True)
        cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
        for s in a.subjects:
            build(s, cache)
            json.dump(cache, open(cache_path, 'w'), indent=1)
