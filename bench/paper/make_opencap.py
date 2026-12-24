"""OpenCap LabValidation (9 subjects with video, sessions 0 and 1) -> scenes of the comparison, common.py format.

    ~/collaborice_ws/.venv/bin/python bench/paper/make_opencap.py extract              # the needed files -> $OPENCAP_DIR (8.7 GB)
    PYTHONPATH=... ~/collaborice_ws/.venv/bin/python bench/paper/make_opencap.py calibrate [scene ...]   # YOLO on CPU, few frames
    ~/collaborice_ws/.venv/bin/python bench/paper/make_opencap.py build [scene ...]
    ~/collaborice_ws/.venv/bin/python bench/paper/make_opencap.py check [scene ...]

calibrate needs the newer ultralytics of ~/.cache/bench_estimators/site (yolo26 weights); it is inserted in sys.path by the script.

Scenes: opencap_s<subject>_<session digit>, e.g. opencap_s2_0. One segment per dynamic trial (static* skipped), cameras c0..c4, ticks
at 15 Hz (every 4th frame of the 60 fps videos, which start at mocap time 0). No 2D detection is made here: detect.py reads the
videos that frames.json points to (kind "videos": source per segment and camera, frame per tick and camera, dist per camera).

WORLD. Metres, z up, origin on the mocap origin at floor level: X_world = Q (X_trc - o) / 1000, Q: (x, y, z) -> (x, -z, y), o =
(0, floor, 0) in trc mm, floor = 2nd percentile of the lowest foot marker over the dynamic trials of the session. The cameras are
the calibration pickles of the session (rotation, translation in the checkerboard frame, mm), carried to the world with the
same transform. The pickles' imageSize says 1280 x 720, but the videos are 720 x 1280 and the intrinsics (cx 366, cy 638) match
the portrait images: the scene size is the video's (w, h).

MOCAP -> CHECKERBOARD. X_board = M X_trc + T (mm). M is the same for all sessions and subjects: a signed axis permutation
M = [[0,0,-1],[0,-1,0],[-1,0,0]] (found by searching the 24 proper rotations). The yaml (mocapToVideoTransform.yaml) is not used
as it stands:
- session 0: M = P R_yaml with the fixed permutation P = [[1,0,0],[0,0,1],[0,-1,0]], which holds on 6 subjects. T is close to
  -M p + C with C ~ (0.000, 0.118, -0.198) m (within 2-3 cm across subjects), so it is a closed form of the yaml position p;
- session 1: R_fromMocap_toVideo has determinant 0 (rows 1 and 3 equal): it is not a rotation, and the closed form of session 0
  does not fit it (31 / 28 px on subject2 against 23 / 21 px for the fitted T). Session 1 is therefore NOT built.
Calibration (calibrate): T minimises the reprojection error of the 12 joints on the YOLO keypoints (soft-L1, f_scale 15 px),
using 2 dynamic trials with 4 frames each and 5 cameras. The time offset of each trial dt (mocap time = video time + dt) is
scanned on a grid of +-0.4 s step 1/120 s on fast-moving frames of cameras 1 and 3, with M and T fixed; a trial is "identified"
when the best offset is not on the grid edge and the residual gain is > 5 px. A third dynamic trial is held out and scored
with the same M, T, dt: the held-out figures are the independent check. This is a calibration, not a measurement: M, T, dt,
both residuals and the yaml comparison are in data/opencap_calibration/<scene>.json.
Person association: per frame, among all the people detected by YOLO, the one whose confident keypoints (conf > 0.3) are
nearest (median px) to the projection of the mocap joints is used; the best-confidence person is not always the right one.
Build rule: a scene is built only when the fit median is <= 15 px and the held-out median is <= 20 px (FIT_MAX_PX, HELD_MAX_PX).
Trial ticks whose time, shifted by dt, falls outside the mocap trace are dropped (not NaN), so NaN in gt() only means a missing
marker. Trials with an unidentified dt keep dt = 0 and a warning is written in calibration.json. This is only the first approximation:
the five cameras are not synchronised with each other, see synchronise() (command sync, then build again).

JOINTS (common.JOINTS, world metres). Shoulders: R_Shoulder / L_Shoulder (no acromion convention is published: not shifted).
Elbows: mean of _med and _lat. Wrists: mean of _radius and _ulna. Hips: R_HJC / L_HJC. Knees and ankles: the centre between the
lateral marker (r_knee, L_knee, r_ankle, L_ankle in the trials) and the medial one. The trials have only the lateral marker, so the
medio-lateral distance m of the medial marker is measured on the static trial of the same subject (r_mknee - r_knee, etc.) and
the centre is lateral + m/2 * u, with u the unit vector towards the midline, perpendicular to the thigh (knee) or to the shank
(ankle). The midline is L_HJC - R_HJC for the right side. Session 1 has no static trial: it uses the static of session 0 of the
same subject. A subject with no static trial with medial markers gets m = 0 (lateral marker only) and it is written in the scene.

OPENCAP OUTPUT. <subject>/MarkerData/Video/{HRNet,OpenPose_highAccuracy}/{2,3,5}-cameras/<trial>_videoAndMocap.trc, at 100 Hz on the
mocap clock, in the frame of the Vicon trc (same transform). Joints: LShoulder, RElbow, ... The results are written with
common.save_result (methods opencap_hrnet / opencap_openpose, net "own", kind "2d", cameras "2" "3" "5", seconds 0) and in
data/<scene>/opencap_results.npz.
"""
import argparse
import json
import os
import pickle
import re
import sys
import time
import zipfile

import cv2
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

ZIP = os.path.expanduser('~/nas/dataset/OpenCap/LabValidation_withVideos.zip')
OPENCAP = os.environ.get('OPENCAP_DIR', '/mnt/esterno/paper/opencap')
CAL = os.path.join(C.DATA, 'opencap_calibration')
SUBJECTS = [2, 3, 4, 5, 7, 8, 9, 10, 11]          # subject6 has no VideoData
SESSIONS = ['Session0', 'Session1']
FPS, EVERY, RATE, PAUSE_MS = 60, 4, 15.0, 2000     # video fps, frames per tick, tick rate, pause between trials
ORDER = {'Session0': ['squats1', 'STS1', 'DJ1', 'squatsAsym1', 'DJAsym1', 'STSweakLegs1', 'DJ2', 'DJ3', 'DJAsym4', 'DJAsym5'],
         'Session1': ['walking1', 'walking2', 'walking3', 'walkingTS1', 'walkingTS2', 'walkingTS4']}
SYNC_CAMS, SYNC_FRAMES = (1, 3), 3                 # cameras and frames per trial that estimate the time offset
DT_GRID = np.arange(-0.4, 0.4001, 1 / 120)      # candidate time offsets (s)
FIT_MAX_PX, HELD_MAX_PX = 15.0, 20.0               # a session above these medians is not built: the fit of its transform fails
FIT_FRAMES, HELD_FRAMES = (0.2, 0.4, 0.6, 0.8), (0.3, 0.5, 0.7, 0.9)   # fractions of the video, fit trials / held-out trial
COCO12 = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]                      # common.JOINTS in the COCO skeleton
OC_NAMES = ['LShoulder', 'RShoulder', 'LElbow', 'RElbow', 'LWrist', 'RWrist', 'LHip', 'RHip', 'LKnee', 'RKnee', 'LAnkle', 'RAnkle']
FOOT = ['r_calc', 'L_calc', 'r_toe', 'L_toe', 'r_5meta', 'L_5meta']
Q = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])                          # trc (y up) -> world (z up), det +1
KEEP = [r'sessionMetadata\.yaml', r'VideoData/Session[01]/mocapToVideoTransform\.yaml',
        r'VideoData/Session[01]/Cam\d/cameraIntrinsicsExtrinsics\.pickle', r'VideoData/Session[01]/Cam\d/[^/]+/[^/]+_syncdWithMocap\.avi',
        r'MarkerData/Mocap/[^/]+\.trc', r'MarkerData/Video/(?:HRNet|OpenPose_highAccuracy)/(?:2|3|5)-cameras/[^/]+_videoAndMocap\.trc',
        r'OpenSimData/Mocap/IK/[^/]+\.mot', r'OpenSimData/Mocap/Model/[^/]+_scaled\.(?:osim|mot)']
_NET = None


def scene_name(subj, sess):
    return 'opencap_s%d_%s' % (subj, sess[-1])


def parse_scene(name):
    s, d = re.fullmatch(r'opencap_s(\d+)_(\d)', name).groups()
    return int(s), 'Session' + d


def scenes(names):
    return names or [scene_name(s, x) for s in SUBJECTS for x in SESSIONS]


def cal_path(name):
    return os.path.join(CAL, name + '.json')


# ----------------------------- files -----------------------------
def extract():
    """Copies the files of KEEP from the zip: zipfile reads only the members listed."""
    pats = [re.compile(r'LabValidation_withVideos/subject(?:%s)/' % '|'.join(map(str, SUBJECTS)) + p + '$') for p in KEEP]
    zf = zipfile.ZipFile(ZIP)
    members = [i for i in zf.infolist() if not i.is_dir() and any(p.match(i.filename) for p in pats)]
    print(len(members), 'files,', round(sum(i.file_size for i in members) / 1e9, 2), 'GB', flush=True)
    t0 = time.time()
    for k, i in enumerate(members):
        dst = os.path.join(OPENCAP, i.filename[len('LabValidation_withVideos/'):])
        if os.path.exists(dst) and os.path.getsize(dst) == i.file_size:
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with zf.open(i) as src, open(dst + '.part', 'wb') as out:
            for block in iter(lambda: src.read(1 << 22), b''):
                out.write(block)
        os.replace(dst + '.part', dst)
        if k % 200 == 0:
            print(k, '/', len(members), round(time.time() - t0), 's', flush=True)
    print('extracted to', OPENCAP, flush=True)


class _Restricted(pickle.Unpickler):
    """numpy arrays only: the calibration pickles come from the network and are not trusted."""
    ALLOW = {('numpy.core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype'),
             ('numpy.core.multiarray', 'scalar'), ('_codecs', 'encode'), ('collections', 'OrderedDict'), ('builtins', 'set')}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOW:
            raise pickle.UnpicklingError('refused %s.%s' % (module, name))
        return super().find_class(module, name)


def subject_dir(subj):
    return os.path.join(OPENCAP, 'subject%d' % subj)


def session_dir(subj, sess):
    return os.path.join(subject_dir(subj), 'VideoData', sess)


def mocap_path(subj, trial):
    return os.path.join(subject_dir(subj), 'MarkerData', 'Mocap', trial + '.trc')


def video(subj, sess, cam, trial):
    return os.path.join(session_dir(subj, sess), 'Cam%d' % cam, trial, trial + '_syncdWithMocap.avi')


def trials(subj, sess):
    """Dynamic trials of the session with the mocap trc and the five synchronised videos; ORDER first."""
    base = os.path.join(session_dir(subj, sess), 'Cam0')
    if not os.path.isdir(base):
        return []
    found = [tr for tr in sorted(os.listdir(base)) if not tr.startswith('static') and os.path.isdir(os.path.join(base, tr))
             and all(os.path.exists(video(subj, sess, c, tr)) for c in range(5)) and os.path.exists(mocap_path(subj, tr))]
    pref = [t for t in ORDER[sess] if t in found]
    return pref + [t for t in found if t not in pref]


def load_calibration(subj, sess):
    """K (5 x 3 x 3), R (5 x 3 x 3), t (5 x 3, mm) in the checkerboard frame, distortion D (5 x 5)."""
    cal = []
    for c in range(5):
        with open(os.path.join(session_dir(subj, sess), 'Cam%d' % c, 'cameraIntrinsicsExtrinsics.pickle'), 'rb') as f:
            cal.append(_Restricted(f).load())
    return dict(K=np.array([c['intrinsicMat'] for c in cal], float), R=np.array([c['rotation'] for c in cal], float),
                t=np.array([c['translation'].ravel() for c in cal], float),
                D=np.array([c['distortion'].ravel()[:5] for c in cal], float))


def yaml_transform(subj, sess):
    import yaml
    d = yaml.safe_load(open(os.path.join(session_dir(subj, sess), 'mocapToVideoTransform.yaml')))
    return np.array(d['R_fromMocap_toVideo'], float), np.array(d['position_fromMocapOrigin_toVideoOrigin'], float)


def read_trc(path):
    """-> marker names, time (s), markers (N x M x 3, the file's unit), unit."""
    lines = open(path, encoding='latin-1').read().splitlines()
    unit = lines[2].split('\t')[4]
    head = lines[3].split('\t')[2:]
    names = [h.strip() for i, h in enumerate(head) if h.strip() and i % 3 == 0]
    rows = [l.split('\t') for l in lines[5:] if l.strip()]
    arr = np.array([[float(x) if x.strip() else np.nan for x in r[:2 + 3 * len(names)]] for r in rows], float)
    return names, arr[:, 1], arr[:, 2:].reshape(len(arr), len(names), 3), unit


def sample(t_src, X, t_dst):
    """Linear interpolation of X (N x ...) at t_dst (s): NaN outside the source, or where a neighbour is NaN."""
    flat = X.reshape(len(X), -1)
    i1 = np.clip(np.searchsorted(t_src, t_dst), 1, len(t_src) - 1)
    i0 = i1 - 1
    w = ((t_dst - t_src[i0]) / (t_src[i1] - t_src[i0]))[:, None]
    out = flat[i0] * (1 - w) + flat[i1] * w
    out[(t_dst < t_src[0]) | (t_dst > t_src[-1])] = np.nan
    return out.reshape((len(t_dst),) + X.shape[1:])


# ----------------------------- mocap joints -----------------------------
def by_name(names, X):
    return {n: X[:, i] for i, n in enumerate(names)}


def midline_unit(mid, v):
    """Unit vector of mid made perpendicular to v (per frame)."""
    vh = v / np.linalg.norm(v, axis=-1, keepdims=True)
    u = mid - (mid * vh).sum(-1, keepdims=True) * vh
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def medial_distances(subj):
    """Medio-lateral distance (mm) of the medial knee and ankle markers from the lateral ones, on the static trial of the subject
    (session 0). -> dict, source (text). Zero, and flagged, when there is no static trial with medial markers."""
    out = {k: 0. for k in ('R_knee', 'L_knee', 'R_ankle', 'L_ankle')}
    folder = os.path.join(subject_dir(subj), 'MarkerData', 'Mocap')
    stat = sorted(f[:-4] for f in os.listdir(folder) if f.startswith('static') and f.endswith('.trc')) if os.path.isdir(folder) else []
    if not stat:
        return out, 'no static trial'
    names, _, X, _ = read_trc(mocap_path(subj, stat[0]))
    g = by_name(names, X)
    need = ['r_mknee', 'L_mknee', 'r_mankle', 'L_mankle']
    if not all(n in g for n in need):
        return out, 'static trial %s without medial markers' % stat[0]
    for s in 'LR':
        lat = 'r' if s == 'R' else 'L'
        hjc, ohjc = g[s + '_HJC'], g[('L' if s == 'R' else 'R') + '_HJC']
        mid = ohjc - hjc                                   # towards the midline, for both sides
        knee, ankle = g[lat + '_knee'], g[lat + '_ankle']
        for joint, lat_m, med_m, v in (('knee', knee, g[lat + '_mknee'], knee - hjc),
                                       ('ankle', ankle, g[lat + '_mankle'], ankle - knee)):
            u = midline_unit(mid, v)
            out['%s_%s' % (s, joint)] = float(np.nanmean(((med_m - lat_m) * u).sum(-1)))
    return out, stat[0]


def joints_trc(names, X, med):
    """N x 12 x 3 (trc mm) in common.JOINTS order, from the markers of a trial and the medial distances of the subject."""
    g = by_name(names, X)
    out = {}
    for s in 'LR':
        lat = 'r' if s == 'R' else 'L'
        hjc = g[s + '_HJC']
        mid = g[('L' if s == 'R' else 'R') + '_HJC'] - hjc   # towards the midline, for both sides
        knee, ankle = g[lat + '_knee'], g[lat + '_ankle']
        out[s + 'sh'] = g[s + '_Shoulder']
        out[s + 'el'] = (g[s + '_elbow_med'] + g[s + '_elbow_lat']) / 2
        out[s + 'wr'] = (g[s + '_wrist_radius'] + g[s + '_wrist_ulna']) / 2
        out[s + 'hip'] = hjc
        out[s + 'kn'] = knee + 0.5 * med['%s_knee' % s] * midline_unit(mid, knee - hjc)
        out[s + 'an'] = ankle + 0.5 * med['%s_ankle' % s] * midline_unit(mid, ankle - knee)
    return np.stack([out[k] for k in ('Lsh', 'Rsh', 'Lel', 'Rel', 'Lwr', 'Rwr', 'Lhip', 'Rhip', 'Lkn', 'Rkn', 'Lan', 'Ran')], 1)


def mocap(subj, sess, trial):
    """-> time (s), joints12 (N x 12 x 3, trc mm, at the native 100 Hz). The medial distances come from the static trial."""
    names, t, X, unit = read_trc(mocap_path(subj, trial))
    assert unit == 'mm', unit
    return t, joints_trc(names, X, load_medial(subj)[0])


def to_world(P, o):
    """trc mm -> world m: (P - o) Q^T / 1000."""
    return (P - o) @ Q.T / 1000.


def floor_level(subj, sess):
    ys = []
    for tr in trials(subj, sess):
        names, _, X, _ = read_trc(mocap_path(subj, tr))
        g = by_name(names, X)
        feet = [g[n][:, 1] for n in FOOT if n in g]
        ys.append(np.nanmin(np.stack(feet, 1), axis=1))
    y = np.concatenate(ys)
    return float(np.nanpercentile(y[np.isfinite(y)], 2))


MED = {}


def load_medial(subj):
    """-> (medial distances dict, source text), computed once per subject."""
    if subj not in MED:
        MED[subj] = medial_distances(subj)
    return MED[subj]


# ----------------------------- calibration -----------------------------
def signed_rotations():
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for sg in itertools.product([1, -1], repeat=3):
            P = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, sg)):
                P[r, c] = s
            if round(np.linalg.det(P)) == 1:
                out.append(P)
    return out


def ensure_yolo():
    global _NET
    if _NET is None:
        sys.path.insert(0, os.path.expanduser('~/.cache/bench_estimators/site'))   # yolo26 needs its ultralytics
        from ultralytics import YOLO
        _NET = YOLO(os.path.expanduser('~/.cache/bench_estimators/yolo26s-pose.pt'))
    return _NET


def detections(name, subj, sess, items):
    """items: (trial, cam, frame). Keypoints (N x 17 x 3, pixels) of every person seen there, cached in data/opencap_calibration."""
    os.makedirs(CAL, exist_ok=True)
    path = os.path.join(CAL, name + '_det.npz')
    cache = dict(np.load(path)) if os.path.exists(path) else {}
    todo = sorted({(tr, c, f) for tr, c, f in items if '%s|%d|%d' % (tr, c, f) not in cache})
    if todo:
        net, caps = ensure_yolo(), {}
        for tr, c, f in todo:
            if (tr, c) not in caps:
                caps[(tr, c)] = cv2.VideoCapture(video(subj, sess, c, tr))
            caps[(tr, c)].set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = caps[(tr, c)].read()
            if not ok:
                raise RuntimeError('cannot read frame %d of %s cam %d' % (f, tr, c))
            r = net(img, verbose=False, device='cpu')[0]
            kp = r.keypoints.data.cpu().numpy() if r.keypoints is not None and len(r.keypoints) else np.zeros((0, 17, 3))
            cache['%s|%d|%d' % (tr, c, f)] = kp.astype(np.float32)
        np.savez_compressed(path, **cache)
    return cache


def nframes(subj, sess, trial):
    return int(cv2.VideoCapture(video(subj, sess, 0, trial)).get(cv2.CAP_PROP_FRAME_COUNT))


def fast_frames(subj, sess, trial, k=SYNC_FRAMES):
    """k video frames, at least 8 apart, where the mocap joints move fastest: there the time offset is identifiable."""
    t, P = mocap(subj, sess, trial)
    Pv = sample(t, P, np.arange(nframes(subj, sess, trial)) / FPS)
    speed = np.nan_to_num(np.nanmean(np.linalg.norm(np.diff(Pv, axis=0), axis=-1), axis=1))
    speed = np.r_[speed, speed[-1:]]
    chosen = []
    for i in np.argsort(-speed):
        if all(abs(int(i) - j) >= 8 for j in chosen):
            chosen.append(int(i))
        if len(chosen) == k:
            break
    return sorted(chosen)


def calibration_items(subj, sess, tr_all, fit_tr, held_tr):
    """Fit trials: 4 frames x 5 cameras. Held-out trial: 4 other frames x 5 cameras. Other trials: fast frames x 2 cameras, only
    to estimate their time offset."""
    items = []
    for tr in fit_tr:
        items += [(tr, c, int(nframes(subj, sess, tr) * q)) for q in FIT_FRAMES for c in range(5)]
    for tr in held_tr:
        items += [(tr, c, int(nframes(subj, sess, tr) * q)) for q in HELD_FRAMES for c in range(5)]
    for tr in tr_all:
        if tr not in fit_tr and tr not in held_tr:
            items += [(tr, c, f) for f in fast_frames(subj, sess, tr) for c in SYNC_CAMS]
    return items


def observations(subj, sess, tr_list, det, sync):
    """Per camera: the mocap points of every frame (n x 12 x 3, trc mm, at f / 60 + the trial's time offset) and the people the
    detector saw there (candidates: N x 12 x 2 pixels, confidences). The person is chosen by choose()."""
    groups = {c: ([], [], []) for c in range(5)}
    for tr in tr_list:
        t, P = mocap(subj, sess, tr)
        for key, kp in det.items():
            trial, cam, f = key.split('|')
            if trial != tr or not len(kp):
                continue
            X = sample(t, P, np.array([int(f) / FPS + sync[tr]['dt']]))[0]
            if not np.isfinite(X).all():
                continue
            g = groups[int(cam)]
            g[0].append(X)
            g[1].append(kp[:, COCO12, :2].astype(float))
            g[2].append(kp[:, COCO12, 2].astype(float))
    return {c: g for c, g in groups.items() if g[0]}


def projected(X, M, T, S, c):
    """mocap points (n x 12 x 3, trc mm) of camera c under M, T: pixels (n x 12 x 2)."""
    B = (X @ M.T + T).reshape(-1, 3) @ S['R'][c].T + S['t'][c]
    pr, _ = cv2.projectPoints(np.ascontiguousarray(B.reshape(-1, 1, 3)), np.zeros(3), np.zeros(3), S['K'][c], S['D'][c])
    return pr.reshape(len(X), 12, 2)


def choose(T, M, groups, S):
    """Per camera and frame, the candidate person nearest to the projection of the mocap points (median over the joints seen).
    The mocap says where the subject is, so the other people in the view (seen with high confidence in cam4) are not used."""
    out = {}
    for c, (X, cand, conf) in groups.items():
        X = np.array(X)
        pred = projected(X, M, T, S, c)
        px, cf = [], []
        for i in range(len(X)):
            d = np.where(conf[i] > 0.3, np.linalg.norm(cand[i] - pred[i][None], axis=-1), np.nan)      # persons x 12
            score = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.inf for r in d])
            k = int(np.argmin(score))
            px.append(cand[i][k])
            cf.append(conf[i][k])
        out[c] = (X, np.array(px), np.array(cf))
    return out


def residuals(T, M, ch, S):
    """Pixel residuals (confident joints) of the chosen people."""
    return np.concatenate([(projected(X, M, T, S, c) - px)[cf > 0.3] for c, (X, px, cf) in ch.items()] or [np.zeros((0, 2))])


def fit_translation(M, groups, S, T0, rounds=3):
    """Translation for a rotation M: the people are re-chosen and T refitted, a few rounds."""
    T = T0
    for _ in range(rounds):
        ch = choose(T, M, groups, S)
        T = least_squares(lambda x: residuals(x, M, ch, S).ravel(), T, loss='soft_l1', f_scale=15, max_nfev=100).x
    return T, choose(T, M, groups, S)


def scan_dt(subj, sess, trial, det, M, T, S):
    """Time offset of a trial (mocap time = frame / 60 + dt) that minimises the median reprojection error, with M, T fixed.
    identified: the error curve has a clear minimum inside the grid (flat trials, e.g. squats, are not identified)."""
    t, P = mocap(subj, sess, trial)
    keys = [k for k in det if k.split('|')[0] == trial and len(det[k])]
    errs = []
    for dt in DT_GRID:
        groups = {}
        for key in keys:
            _, cam, f = key.split('|')
            X = sample(t, P, np.array([int(f) / FPS + dt]))[0]
            if not np.isfinite(X).all():
                continue
            g = groups.setdefault(int(cam), ([], [], []))
            g[0].append(X)
            g[1].append(det[key][:, COCO12, :2].astype(float))
            g[2].append(det[key][:, COCO12, 2].astype(float))
        r = np.linalg.norm(residuals(T, M, choose(T, M, groups, S), S), axis=1) if groups else np.zeros(0)
        errs.append(float(np.median(r)) if len(r) else np.inf)
    errs = np.array(errs)
    i = int(np.argmin(errs))
    zero = int(np.argmin(np.abs(DT_GRID)))
    edge = i in (0, len(DT_GRID) - 1)
    span = float(errs[np.isfinite(errs)].max() - errs[i]) if np.isfinite(errs).any() else 0.
    return dict(dt=round(float(DT_GRID[i]), 4), median_px=round(float(errs[i]), 2), median_px_at_0=round(float(errs[zero]), 2),
                identified=bool(not edge and span > 5 and np.isfinite(errs[i])), frames=len(keys))


def calibrate(name):
    subj, sess = parse_scene(name)
    tr_all = trials(subj, sess)
    fit_tr, held_tr = tr_all[:2], tr_all[2:3]
    det = detections(name, subj, sess, calibration_items(subj, sess, tr_all, fit_tr, held_tr))
    S = load_calibration(subj, sess)
    sync = {tr: dict(dt=0.) for tr in tr_all}
    groups = observations(subj, sess, fit_tr, det, sync)
    Xall = np.concatenate([np.array(g[0]).reshape(-1, 3) for g in groups.values()])
    # the point nearest to the optical axes (checkerboard frame, mm), a start for the translation
    Cc = -np.einsum('cji,cj->ci', S['R'], S['t']); Dir = S['R'][:, 2, :]
    A = sum(np.eye(3) - np.outer(d, d) for d in Dir)
    b = sum((np.eye(3) - np.outer(d, d)) @ c for d, c in zip(Dir, Cc))
    Qa, cen = np.linalg.solve(A, b), Xall.mean(0)
    scores = []
    for M in signed_rotations():
        T, ch = fit_translation(M, groups, S, Qa - M @ cen)
        scores.append((float(np.median(np.linalg.norm(residuals(T, M, ch, S), axis=1))), M, T))
    scores.sort(key=lambda z: z[0])
    _, M, T = scores[0]
    # time offsets and translation, alternately (M fixed): each trial's offset with T, then T with the offsets
    for _ in range(2):
        for tr in tr_all:
            sync[tr] = scan_dt(subj, sess, tr, det, M, T, S)
        T, _ = fit_translation(M, observations(subj, sess, fit_tr, det, sync), S, T)
    for tr in tr_all:
        sync[tr] = scan_dt(subj, sess, tr, det, M, T, S)
    fit = np.linalg.norm(residuals(T, M, choose(T, M, observations(subj, sess, fit_tr, det, sync), S), S), axis=1)
    hel_ch = choose(T, M, observations(subj, sess, held_tr, det, sync), S) if held_tr else {}
    hel = np.linalg.norm(residuals(T, M, hel_ch, S), axis=1) if held_tr else np.zeros(0)
    R_y, p_y = yaml_transform(subj, sess)
    det_y = float(np.linalg.det(R_y))
    cal = dict(M=M.astype(int).tolist(), T=np.round(T, 1).tolist(), fit_trials=fit_tr, held_trial=held_tr[0] if held_tr else None,
               fit=dict(median_px=float(np.median(fit)), frac15=float(np.mean(fit < 15)), joints=int(len(fit))),
               held=dict(median_px=float(np.median(hel)) if len(hel) else None,
                         frac15=float(np.mean(hel < 15)) if len(hel) else None, joints=int(len(hel))),
               sync=sync, runner_up=[dict(median_px=round(s[0], 2), M=s[1].astype(int).tolist()) for s in scores[1:3]],
               yaml=dict(R=R_y.tolist(), p=p_y.tolist(), det=round(det_y, 6)),
               medial_mm=load_medial(subj)[0], static=load_medial(subj)[1])
    if abs(det_y) > 1e-6:
        cal['yaml_P_axes'] = (M @ R_y.T).round().astype(int).tolist()
        cal['yaml_T_plus_Mp_m'] = np.round(T / 1000 + M @ p_y, 3).tolist()
    os.makedirs(CAL, exist_ok=True)
    json.dump(cal, open(cal_path(name), 'w'), indent=1)
    print(name, 'M', cal['M'], 'T(m)', np.round(T / 1000, 3).tolist(), '| fit', trials_str(fit_tr), 'median %.1f px' % cal['fit']['median_px'],
          '| held-out', held_tr[0] if held_tr else '-', ('median %.1f px' % cal['held']['median_px']) if held_tr else '',
          '| dt', {k: v['dt'] for k, v in sync.items() if v['identified']}, flush=True)


def trials_str(t):
    return ','.join(t)


# ----------------------------- synchronisation of the cameras -----------------------------
OFFSETS = np.arange(-180, 181) / 120.      # s


def synchronise(name):
    """
    The phones do not start together, although the videos are called "syncdWithMocap": up to 0.3 s between two cameras, different
    in every trial. From the YOLO26x keypoints of all the ticks (detect.py on the scene built without this), the offset of each
    trial and camera (mocap time = video time + offset) and one rigid correction for the five cameras together, alternately.
    Then the scene has to be built again, and its detections made again. Written in opencap_calibration/<scene>_sync.json.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    s, (subj, sess) = C.Scene(name), parse_scene(name)
    frame = np.array(json.load(open(os.path.join(s.root, 'frames.json')))['frame'])
    o = np.array(json.load(open(os.path.join(s.root, 'calibration.json')))['world']['origin_trc_mm'])
    traces = [(t, to_world(P, o)) for t, P in (mocap(subj, sess, tr) for tr in s.segment_names)]
    W, seen = np.linalg.inv(s.E), {}
    for c in range(5):
        d = np.load(os.path.join(s.root, 'parts', 'yolo26x_%d.npz' % c))
        best = {int(d['tick'][i]): i for i in np.argsort(d['score'])}
        for k in range(len(traces)):
            ticks = [t for t in sorted(best) if s.segment[t] == k]
            uv = d['uv'][[best[t] for t in ticks]][:, 5:]
            seen[k, c] = frame[ticks, c] / FPS, np.where(uv[..., 2:] > 0.6, uv[..., :2], np.nan)

    def error(x, k, c, offset, every=1):
        t, uv = (a[::every] for a in seen[k, c])
        X = sample(*traces[k], t + offset) @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:]
        h = (X @ W[c][:3, :3].T + W[c][:3, 3]) @ s.K[c].T
        return h[..., :2] / h[..., 2:] - uv

    def offsets(x):
        out, px = {}, {}
        for k, c in seen:
            e = np.array([np.linalg.norm(error(x, k, c, d), axis=-1) for d in OFFSETS])
            e = np.where(np.isfinite(e).mean(axis=(1, 2)) > 0.5, np.nanmean(np.minimum(e, 60), axis=(1, 2)), np.inf)
            i = int(np.argmin(e))
            assert 0 < i < len(OFFSETS) - 1, 'offset out of range: %s c%d %.2f s' % (s.segment_names[k], c, OFFSETS[i])
            a, b, d = e[i - 1:i + 2]
            out[k, c] = OFFSETS[i] + (0.5 * (a - d) / (a - 2 * b + d) / 120 if np.isfinite(a + d) else 0)
            px[k, c] = b
        return out, px
    x = np.zeros(6)
    for _ in range(4):
        found, px = offsets(x)

        def residuals_of(x):
            r = np.concatenate([error(x, k, c, found[k, c], 5).ravel() for k, c in seen])
            return np.where(np.isfinite(r), r, 0)
        x = least_squares(residuals_of, x, loss='soft_l1', f_scale=6, x_scale=0.01).x
    found, px = offsets(x)
    json.dump(dict(rigid=x.tolist(), offsets={tr: [float(found[k, c]) for c in range(5)] for k, tr in enumerate(s.segment_names)},
                   px={tr: [round(float(px[k, c]), 1) for c in range(5)] for k, tr in enumerate(s.segment_names)}),
              open(os.path.join(CAL, name + '_sync.json'), 'w'), indent=1)
    v = np.array([[found[k, c] for c in range(5)] for k in range(len(traces))])
    print(name, 'rotation %.2f deg, shift %.1f cm' % (np.degrees(np.linalg.norm(x[:3])), 100 * np.linalg.norm(x[3:])),
          '| offsets %.3f..%.3f s, between cameras up to %.3f s' % (v.min(), v.max(), np.ptp(v, axis=1).max()),
          '| px %.1f, worst %.1f' % (np.mean(list(px.values())), max(px.values())), flush=True)


# ----------------------------- scenes -----------------------------
def world_cameras(S, M, T, o):
    """E (5 x 4 x 4, camera -> world, metres) for X_cam = R_c (M (Q^T X_w + o) + T) + t_c, mm in the world."""
    E = []
    for c in range(5):
        Rwc = S['R'][c] @ M @ Q.T
        twc = S['R'][c] @ (M @ o + T) + S['t'][c]
        Rcw, Cen = Rwc.T, -Rwc.T @ twc / 1000.
        E.append(np.block([[Rcw, Cen[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
    return np.array(E)


def project_world(Xw, E, K, D):
    """world m (N x 3) -> pixels, for one camera (E camera -> world)."""
    Rcw, Cen = E[:3, :3], E[:3, 3]
    Xc = ((Xw - Cen) @ Rcw).reshape(-1, 1, 3)
    pr, _ = cv2.projectPoints(np.ascontiguousarray(Xc), np.zeros(3), np.zeros(3), K, D)
    return pr.reshape(-1, 2)


def build(name):
    subj, sess = parse_scene(name)
    cal = json.load(open(cal_path(name)))
    if not (cal['fit']['median_px'] <= FIT_MAX_PX and (cal['held']['median_px'] or 0) <= HELD_MAX_PX):
        print(name, 'NOT BUILT: the transform does not fit (fit %.1f px, held-out %s px)'
              % (cal['fit']['median_px'], cal['held']['median_px']), flush=True)
        return False
    M, T = np.array(cal['M'], float), np.array(cal['T'], float)
    S = load_calibration(subj, sess)
    o = np.array([0., floor_level(subj, sess), 0.])
    E = world_cameras(S, M, T, o)
    sync_path = os.path.join(CAL, name + '_sync.json')              # see synchronise()
    sync = json.load(open(sync_path)) if os.path.exists(sync_path) else None
    med, med_src = load_medial(subj)
    tr_list = trials(subj, sess)
    cams = ['c%d' % c for c in range(5)]
    video_sizes = []
    for c in range(5):
        cap = cv2.VideoCapture(video(subj, sess, c, tr_list[0]))
        video_sizes.append([int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))])
    K = S['K']
    t_ms, seg, seg_names, gt, src, frames, seg_start = [], [], [], [], [], [], []
    oc = {m: [] for m in ('hrnet_2', 'hrnet_3', 'hrnet_5', 'openpose_2', 'openpose_3', 'openpose_5')}
    cursor, warnings = 0.0, []
    for k, tr in enumerate(tr_list):
        nf = [int(cv2.VideoCapture(video(subj, sess, c, tr)).get(cv2.CAP_PROP_FRAME_COUNT)) for c in range(5)]
        n = (min(nf) - 1) // EVERY + 1
        idx = np.arange(n)
        t_vid = idx * EVERY / FPS
        dt = 0. if sync else cal['sync'][tr]['dt']            # mocap time = video time + dt
        if not sync and not cal['sync'][tr]['identified']:
            warnings.append('%s: time offset not identified, dt=0' % tr)
        t_m, P = mocap(subj, sess, tr)
        # ticks whose mocap time falls outside the trace have no ground truth: drop them,
        # so that NaN in gt() only means a missing marker
        inside = (t_vid + dt >= t_m[0]) & (t_vid + dt <= t_m[-1])
        if not inside.all():
            warnings.append('%s: %d ticks dropped (outside the mocap trace)' % (tr, int((~inside).sum())))
        idx = idx[inside]
        t_vid = t_vid[inside]
        n = len(idx)
        if n == 0:
            warnings.append('%s: no tick inside the mocap trace, trial skipped' % tr)
            continue
        gt_tr = to_world(sample(t_m, P, t_vid + dt), o)
        seg_start.append(len(gt))
        gt.extend(list(gt_tr))
        t_ms.extend(list(cursor + np.arange(n) * 1000 / RATE))
        seg.extend([k] * n)
        seg_names.append(tr)
        src.append([video(subj, sess, c, tr) for c in range(5)])
        f = np.round((t_vid[:, None] - (sync['offsets'][tr] if sync else np.zeros(5))) * FPS).astype(int)   # of each camera
        frames.extend(np.where((f >= 0) & (f < nf), f, -1).tolist())
        for method, nd in (('HRNet', 'hrnet'), ('OpenPose_highAccuracy', 'openpose')):
            for ncam in (2, 3, 5):
                p = os.path.join(subject_dir(subj), 'MarkerData', 'Video', method, '%d-cameras' % ncam, tr + '_videoAndMocap.trc')
                key = '%s_%d' % (nd, ncam)
                if not os.path.exists(p):
                    warnings.append('missing %s' % p)
                    oc[key].extend([np.full((12, 3), np.nan)] * n)
                    continue
                names, t_oc, Xo, _ = read_trc(p)
                g = by_name(names, Xo)
                J = np.stack([g[nm] for nm in OC_NAMES], 1)
                oc[key].extend(list(to_world(sample(t_oc, J, t_vid + dt), o)))
        cursor = t_ms[-1] + PAUSE_MS
    gt = np.array(gt).reshape(-1, 1, 12, 3)
    t_ms = np.array(t_ms)
    # the board-frame route and the world route must give the same pixels
    tr0 = tr_list[0]
    t_m, P = mocap(subj, sess, tr0)
    Pb = (sample(t_m, P, np.array([0.5]))[0] @ M.T + T)
    Xw = to_world(sample(t_m, P, np.array([0.5]))[0], o)
    for c in range(5):
        pb, _ = cv2.projectPoints((Pb @ S['R'][c].T + S['t'][c]).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K[c], S['D'][c])
        assert np.abs(pb.reshape(-1, 2) - project_world(Xw, E[c], K[c], S['D'][c])).max() < 1e-3, 'frames do not agree'
    if sync:                                                        # X_cam = W (R X + t): the correction, on the camera side
        from scipy.spatial.transform import Rotation
        rigid = np.eye(4)
        rigid[:3, :3], rigid[:3, 3] = Rotation.from_rotvec(sync['rigid'][:3]).as_matrix(), sync['rigid'][3:]
        E = np.linalg.inv(np.linalg.inv(E) @ rigid)
    K_list = [K[c] for c in range(5)]
    C.write_scene(name, 'opencap', cams, K_list, E, [[video_sizes[c][0], video_sizes[c][1]] for c in range(5)], t_ms, seg,
                  seg_names, gt)
    root = os.path.join(C.DATA, name)
    json.dump(dict(kind='videos', source=src, frame=frames, dist=[S['D'][c].tolist() for c in range(5)], segment_start=seg_start),
              open(os.path.join(root, 'frames.json'), 'w'))
    json.dump(dict(cal, world=dict(Q=Q.tolist(), origin_trc_mm=o.tolist(), video_size=video_sizes, warnings=warnings,
                                   medial_mm=med, medial_static=medial_distances(subj)[1],
                                   medial_source=med_src, ticks=len(t_ms), trials=tr_list)),
              open(os.path.join(root, 'calibration.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(root, 'opencap_results.npz'), **{k: np.array(v).reshape(-1, 12, 3) for k, v in oc.items()})
    for key, poses in oc.items():
        nd, ncam = key.split('_')
        pose = np.array(poses).reshape(-1, 12, 3)
        frames_out = [[(0, p)] if np.isfinite(p).any() else [] for p in pose]
        C.save_result(name, 'opencap_' + nd, 'own', '2d', ncam, frames_out, 0.0)
    print(name, len(tr_list), 'trials', len(t_ms), 'ticks', 'ground truth coverage %.2f' % np.isfinite(gt).mean(),
          'warnings', warnings, flush=True)
    return True


# ----------------------------- check -----------------------------
def check(name):
    subj, sess = parse_scene(name)
    if not os.path.exists(os.path.join(C.DATA, name, 'scene.json')):
        print(name, 'not built', flush=True)
        return None
    sc = C.Scene(name)
    fr = json.load(open(os.path.join(sc.root, 'frames.json')))
    cal = json.load(open(cal_path(name)))
    o = np.array(json.load(open(os.path.join(sc.root, 'calibration.json')))['world']['origin_trc_mm'])
    held = cal['held_trial']
    det = dict(np.load(os.path.join(CAL, name + '_det.npz')))
    cache = {}
    res = {'fit': [], 'held': []}
    legs, arms = {'held': [], 'fit': []}, {'held': [], 'fit': []}
    cam_res = {c: [] for c in range(5)}
    for key, kp in det.items():
        trial, c, f = key.split('|')
        c, f = int(c), int(f)
        if not len(kp):
            continue
        if trial not in cache:
            t, P = mocap(subj, sess, trial)
            cache[trial] = (t, to_world(P, o))
        t, Xw = cache[trial]
        g = sample(t, Xw, np.array([f / FPS + cal['sync'][trial]['dt']]))[0]
        if not np.isfinite(g).all():
            continue
        pred = project_world(g, sc.E[c], sc.K[c], np.array(fr['dist'][c]))
        cand, conf = kp[:, COCO12, :2].astype(float), kp[:, COCO12, 2].astype(float)
        dist = np.where(conf > 0.3, np.linalg.norm(cand - pred[None], axis=-1), np.nan)          # persons x 12
        score = np.array([np.nanmedian(r) if np.isfinite(r).any() else np.inf for r in dist])
        k = int(np.argmin(score))                                                              # the person nearest to the subject
        ok = conf[k] > 0.3
        d = pred - cand[k]
        grp = 'held' if trial == held else 'fit'
        n = np.linalg.norm(d[ok], axis=1)
        res[grp].extend(n.tolist())
        if grp == 'held':
            cam_res[c].append(n)
        for j in np.flatnonzero(ok):
            (legs if j >= 6 else arms)[grp].append(d[j])
    E = sc.E
    cams = [float(np.linalg.norm(E[c][:3, 3])) for c in range(5)]
    heights = [float(E[c][2, 3]) for c in range(5)]
    out = dict(scene=name, fit_median_px=float(np.median(res['fit'])) if res['fit'] else None,
               held_median_px=float(np.median(res['held'])) if res['held'] else None,
               held_frac15=float(np.mean(np.array(res['held']) < 15)) if res['held'] else None,
               held_per_cam=[float(np.median(np.concatenate(cam_res[c]))) if cam_res[c] else None for c in range(5)],
               legs_offset_px=np.round(np.mean(legs['held'], 0), 1).tolist() if legs['held'] else None,
               arms_offset_px=np.round(np.mean(arms['held'], 0), 1).tolist() if arms['held'] else None,
               cam_distance_m=[round(x, 2) for x in cams], cam_height_m=[round(x, 2) for x in heights],
               gt_coverage=round(float(np.isfinite(sc.gt()).all(-1).mean()), 3))
    for ncam in (2, 3, 5):
        for m in ('opencap_hrnet', 'opencap_openpose'):
            path = C.result_path(name, m, 'own', '2d', str(ncam))
            out['%s_%d_mpjpe_mm' % (m[8:], ncam)] = round(C.summary(C.score(sc, path))['mpjpe'], 1) if os.path.exists(path) else None
    print(json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=['extract', 'calibrate', 'build', 'sync', 'check'])
    ap.add_argument('scenes', nargs='*')
    a = ap.parse_args()
    if a.command == 'extract':
        return extract()
    rows = []
    for name in scenes(a.scenes):
        if a.command == 'calibrate':
            calibrate(name)
        elif a.command == 'build':
            build(name)
        elif a.command == 'sync':
            synchronise(name)
        else:
            rows.append(check(name))
    if a.command == 'check':
        json.dump(rows, open(os.path.join(CAL, 'check.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
