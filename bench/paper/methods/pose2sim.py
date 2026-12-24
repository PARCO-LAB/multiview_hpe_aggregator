"""Pose2Sim (Pagnon et al., https://github.com/perfanalytics/pose2sim; PyPI pose2sim 0.10.51), run on our 2D detections.

Environment (not the repo): ~/.cache/paper/pose2sim, uv venv with Python 3.12, pose2sim 0.10.51, opensim 4.6 (pip).
    ~/.cache/paper/pose2sim/bin/python bench/paper/methods/pose2sim.py <scene> --net <net> --kind 2d [--cameras k6+k8] [--max-ticks N]

Steps, per segment of the scene, in a temporary Pose2Sim project (deleted at the end, under ~/.cache/paper/pose2sim/tmp):
- calibration/Calib.toml: K and the world->camera pose of the scene (R = E_R^T, t = -R E_t, Rodrigues rotation, metres),
  distortion 0 (our points are already undistorted), size of the image. Checked by rebuilding P with Pose2Sim's computeP.
- pose/camNN_json/camNN_FFFFFF_keypoints.json: our 17 COCO keypoints per camera and tick, OpenPose layout (x, y, conf);
  a missing keypoint is 0 0 0, a camera with no detection has an empty "people" list. Frame = segment tick.
- Config.toml: the authors' demo configuration, Demo_MultiPerson if the scene has several people, else Demo_SinglePerson,
  with the changes below. Then Pose2Sim.personAssociation, triangulation and filtering (their defaults: Hampel outlier
  rejection, Butterworth 6 Hz order 4).
- pose-3d/*_P<n>_*_filt_*.trc: read back. Pose2Sim writes them Y-up (its zup2yup, Yup = Zup[:, [1, 2, 0]]): inverted here.
  A coordinate of exactly 0 is "not triangulated" (Pose2Sim writes 0 where it has no value, and its own filters treat 0
  as missing too). The person index n of P<n> is the id, per segment.

Choices (all listed; none tuned on our data, none read from gt.npz):
- pose_model = 'Body' (COCO_17, the model of Pose2Sim for our 17 keypoints in the same order). Their default, Body_with_feet
  (HALPE_26), needs feet that we do not have. Pose2Sim's COCO_17 model triangulates 13 of the 17 keypoints (no eyes, no ears):
  the 12 joints of common.JOINTS are all in it.
- multi_person: true if the median number of detections per camera, maximum over the chosen cameras, is more than 1 (a rule
  on the detections only).
- tracked_keypoint = 'RShoulder' for one person: the default 'Neck' does not exist in COCO_17, and their Config.toml suggests the
  shoulder then. Left alone, their code falls back to the nose, which YOLO does not give of who looks away: whole stretches were
  lost with 2 or 3 cameras (mean error 119 mm instead of 39 on office1 with YOLO26x and 3 cameras).
- frame_rate: ceil(1 / median tick interval in s) (15 Hz on Panoptic, 25 Hz on Shelf: the ticks are the frames).
  frame_range = 'all' (the default 'auto' trims the start and end, and then the tick mapping would not be complete).
- make_c3d = false, display_figures = false, save_filt_plots = false: output formats and figures, they do not change the numbers.
- Not run: poseEstimation (we have the 2D), synchronization (the ticks are already synchronised), markerAugmentation (feet
  needed, COCO_17 does not have them: its documentation says so).
- The gaps: Pose2Sim's default fill_large_gaps_with = 'last_value' holds the last value over the gaps longer than 20 frames
  (their default, kept): such values are estimates in this output.
- Pose2Sim stops with an error when it triangulates nobody in a segment: here that segment stays empty, the others go on.

Variant pose2sim_ik (NOT delivered: --ik runs it and saves it as pose2sim_ik, do not use that result). After the filter, Pose2Sim's scaling and inverse
kinematics with its COCO_17 setup (no augmentation), then the joint centres of the scaled, posed model: the origin of the child
frame of each joint in ground, checked to coincide with the parent frame. It does not work on our data: the IK marker error is
about 10 cm RMS (the same with the yaw of the world changed and with use_simple_model), and the scaled legs and trunk are 10-17 cm
longer than the trc (hip-knee 0.53 m against 0.36 m), while the arms match within 3 cm. Kept as a record of the attempt.

Time: the three Pose2Sim steps as called (for pose2sim_ik also the kinematics), including their own reading and writing of the
files. Our writing of the JSON files, the reading of the .trc files and the conversions are not timed. One process: the BLAS /
OpenMP threads are 1.
"""
import os
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402

WORK = os.path.expanduser('~/.cache/paper/pose2sim/tmp')
# Pose2Sim's own names of the COCO_17 markers, in the order of common.JOINTS (left/right as in their skeletons.py)
P2S_NAMES = {'left_shoulder': 'LShoulder', 'right_shoulder': 'RShoulder', 'left_elbow': 'LElbow', 'right_elbow': 'RElbow',
             'left_wrist': 'LWrist', 'right_wrist': 'RWrist', 'left_hip': 'LHip', 'right_hip': 'RHip', 'left_knee': 'LKnee',
             'right_knee': 'RKnee', 'left_ankle': 'LAnkle', 'right_ankle': 'RAnkle'}


def p2s_package_dir():
    import Pose2Sim
    return Path(Pose2Sim.__file__).resolve().parent


def multi_person(scene, snaps, cams):
    """Median number of detections per camera over the ticks, maximum over the cameras: more than one -> several people."""
    counts = np.array([[len(s[c]) for s in snaps] for c in cams])
    return float(np.median(counts, axis=1).max()) > 1


def write_calibration(path, scene, cams):
    from scipy.spatial.transform import Rotation
    lines = []
    for k, c in enumerate(cams):
        E, K = scene.E[c], scene.K[c]
        R = E[:3, :3].T                       # world -> camera
        t = -R @ E[:3, 3]
        rod = Rotation.from_matrix(R).as_rotvec()
        w, h = scene.size[c]
        name = 'cam%02d' % k
        f = lambda v: repr(float(v))  # noqa: E731  (plain floats in the toml, whatever the numpy version)
        lines.append('[%s]\nname = "%s"\nsize = [ %d, %d ]\n' % (name, name, int(w), int(h)))
        lines.append('matrix = [ [ %s, 0.0, %s ], [ 0.0, %s, %s ], [ 0.0, 0.0, 1.0 ] ]\n' % (f(K[0, 0]), f(K[0, 2]), f(K[1, 1]), f(K[1, 2])))
        lines.append('distortions = [ 0.0, 0.0, 0.0, 0.0 ]\n')
        lines.append('rotation = [ %s, %s, %s ]\n' % tuple(f(v) for v in rod))
        lines.append('translation = [ %s, %s, %s ]\nfisheye = false\n\n' % tuple(f(v) for v in t))
    open(path, 'w').write(''.join(lines))


def check_calibration(calib_file, scene, cams):
    """Rebuilds P with Pose2Sim's own computeP and compares it with the scene: projection and camera centre."""
    from Pose2Sim.common import computeP
    P_p2s = computeP(calib_file)
    worst = 0.
    for k, c in enumerate(cams):
        P_ours = scene.P[c]
        P_ours = P_ours / np.linalg.norm(P_ours)
        P_theirs = P_p2s[k] / np.linalg.norm(P_p2s[k])
        P_theirs = P_theirs * np.sign(np.sum(P_theirs * P_ours))
        worst = max(worst, float(np.abs(P_theirs - P_ours).max()))
        M, m = P_p2s[k][:, :3], P_p2s[k][:, 3]
        centre = -np.linalg.solve(M, m)
        assert np.allclose(centre, scene.centers[c], atol=1e-5), (centre, scene.centers[c])
    assert worst < 1e-5, 'calibration not reproduced: %g' % worst
    return worst


def write_json(pose_dir, snaps, cams, ticks):
    """Our detections of one segment, in Pose2Sim's layout: pose/camNN_json/camNN_FFFFFF_keypoints.json."""
    for k, c in enumerate(cams):
        d = os.path.join(pose_dir, 'cam%02d_json' % k)
        os.makedirs(d, exist_ok=True)
        for f, t in enumerate(ticks):
            people = []
            for kp in snaps[t][c]:
                flat = np.zeros((17, 3))
                ok = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1])
                flat[ok] = kp[ok]
                flat[~ok] = 0.
                people.append({'person_id': [-1], 'pose_keypoints_2d': flat.reshape(-1).tolist(), 'face_keypoints_2d': [],
                               'hand_left_keypoints_2d': [], 'hand_right_keypoints_2d': [], 'pose_keypoints_3d': [],
                               'face_keypoints_3d': [], 'hand_left_keypoints_3d': [], 'hand_right_keypoints_3d': []})
            with open(os.path.join(d, 'cam%02d_%06d_keypoints.json' % (k, f)), 'w') as fh:
                json.dump({'version': 1.3, 'people': people}, fh)


def make_config(path, project, multi, rate):
    import rtoml
    demo = p2s_package_dir() / ('Demo_MultiPerson' if multi else 'Demo_SinglePerson') / 'Config.toml'
    cfg = rtoml.load(demo)
    cfg['project'].update({'project_dir': str(project), 'multi_person': bool(multi), 'frame_rate': int(rate),
                           'frame_range': 'all'})
    cfg['pose']['pose_model'] = 'Body'
    cfg['personAssociation']['single_person']['tracked_keypoint'] = 'RShoulder'
    cfg['triangulation']['make_c3d'] = False
    cfg['filtering'].update({'display_figures': False, 'save_filt_plots': False, 'make_c3d': False})
    cfg['kinematics'].update({'use_augmentation': False, 'parallel_workers_kinematics': False, 'make_bvh': False})
    open(path, 'w').write(rtoml.dumps(cfg))


def read_trc(path):
    """-> frames (int), names, coordinates (T x N x 3) in the world, Z-up metres. Zero = not triangulated: NaN."""
    with open(path) as fh:
        header = [next(fh) for _ in range(5)]
    names = [n.strip() for n in header[3].split('\t')[2::3] if n.strip()]
    a = np.genfromtxt(path, delimiter='\t', skip_header=5, dtype=float)
    a = a.reshape(len(a), -1)
    frames = a[:, 0].astype(int)
    yup = a[:, 2:2 + 3 * len(names)].reshape(len(a), len(names), 3)
    zup = yup[..., [2, 0, 1]]          # inverse of Pose2Sim's zup2yup
    zup[np.all(zup == 0, axis=-1)] = np.nan
    return frames, names, zup


def person_index(path):
    m = re.search(r'_P(\d+)_', path.name)          # several people: P<n>; one person: no index, it is person 0
    return int(m.group(1)) if m else 0


def run_segment(proj, rate, ik):
    """Runs the steps on the project. -> (seconds of the pipeline, seconds of the kinematics,
    [(person, frames, joints)] of the filtered trc, [(person, frames, joints)] of the joint centres)."""
    from Pose2Sim import Pose2Sim
    cfg = str(proj / 'Config.toml')
    t0 = time.perf_counter()
    Pose2Sim.personAssociation(config=cfg)
    try:
        Pose2Sim.triangulation(config=cfg)
    except Exception as e:                      # nobody passes its thresholds in this segment: nothing, the others go on
        if 'No persons have been triangulated' not in str(e):
            raise
        return time.perf_counter() - t0, 0., [], []
    Pose2Sim.filtering(config=cfg)
    t_pipe = time.perf_counter() - t0
    # read before the kinematics: kinematics_all may rewrite these trc files (it adds the markers it needs)
    filt = []
    for path in sorted((proj / 'pose-3d').glob('*_filt_*.trc')):
        frames, names, xyz = read_trc(path)
        idx = [names.index(P2S_NAMES[j]) for j in C.JOINTS]
        filt.append((person_index(path), frames, xyz[:, idx]))
    t_ik, ik_out = 0., []
    if ik:
        t0 = time.perf_counter()
        Pose2Sim.kinematics(config=cfg)
        for mot in sorted((proj / 'kinematics').glob('*_filt_*.mot')):
            frames, yup = joint_centres(mot.with_suffix('.osim'), mot, rate)
            ik_out.append((person_index(mot), frames, yup[..., [2, 0, 1]]))     # Y-up -> Z-up, as for the trc
        t_ik = time.perf_counter() - t0
    return t_pipe, t_ik, filt, ik_out


# Our 12 joints -> the joint of the Pose2Sim model whose centre it is: the origin of the child frame of the joint
# (in the model the parent and child frames of a joint coincide in ground: checked for all of them)
IK_JOINT = {'left_shoulder': 'acromial_l', 'right_shoulder': 'acromial_r', 'left_elbow': 'elbow_l', 'right_elbow': 'elbow_r',
            'left_wrist': 'radius_hand_l', 'right_wrist': 'radius_hand_r', 'left_hip': 'hip_l', 'right_hip': 'hip_r',
            'left_knee': 'walker_knee_l', 'right_knee': 'walker_knee_r', 'left_ankle': 'ankle_l', 'right_ankle': 'ankle_r'}


def joint_centres(osim, mot, rate):
    """Scaled model + IK angles (.mot, one row per frame) -> frames and the 12 joint centres of the posed model, Y-up metres."""
    import opensim
    model = opensim.Model(str(osim))
    state = model.initSystem()
    cs, js = model.getCoordinateSet(), model.getJointSet()
    coords = {cs.get(i).getName(): cs.get(i) for i in range(cs.getSize())}
    frames_of = [js.get(IK_JOINT[j]).getChildFrame() for j in C.JOINTS]
    lines = open(mot).read().splitlines()
    k = lines.index('endheader')
    names = lines[k + 1].split('\t')
    data = np.array([[float(x) for x in ln.split('\t')] for ln in lines[k + 2:] if ln.strip()])
    cols = [(i, coords[n]) for i, n in enumerate(names) if n in coords]
    out = np.full((len(data), len(C.JOINTS), 3), np.nan)
    for r, row in enumerate(data):
        for i, coord in cols:
            coord.setValue(state, float(row[i]), False)
        model.realizePosition(state)
        for j, fr in enumerate(frames_of):
            v = fr.getPositionInGround(state)
            out[r, j] = [v.get(0), v.get(1), v.get(2)]
    frames = np.round(data[:, names.index('time')] * rate).astype(int)
    return frames, out


def main():
    ap = argparse.ArgumentParser(description='Pose2Sim on the 2D detections of a scene')
    ap.add_argument('scene')
    ap.add_argument('--net', required=True)
    ap.add_argument('--kind', default='2d', choices=['2d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--max-ticks', type=int, default=None)
    ap.add_argument('--ik', action='store_true', help='run the kinematics (not delivered: see the header); saves pose2sim_ik too')
    a = ap.parse_args()

    sc = C.Scene(a.scene)
    cams = sc.camera_subset(a.cameras)
    T = len(sc) if a.max_ticks is None else min(len(sc), a.max_ticks)
    snaps = sc.snapshots(a.net, '2d', a.cameras)[:T]
    seg = np.asarray(sc.segment[:T])
    rate = int(np.ceil(1000 / np.median(np.diff(sc.t[:T])) - 0.01))   # 13 for 12.5: its 6 Hz filter needs more than 12
    multi = multi_person(sc, snaps, cams)
    ik = a.ik

    # Pose2Sim writes one file per person and per segment: the segments are contiguous runs of ticks
    frames_out = [[] for _ in range(T)]
    frames_ik = [[] for _ in range(T)]
    sec, sec_ik = 0., 0.
    os.makedirs(WORK, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        for s in np.unique(seg):
            ticks = np.flatnonzero(seg == s)
            assert np.all(np.diff(ticks) == 1), 'segment not contiguous'
            proj = Path(tmp) / ('seg%d' % s)
            (proj / 'calibration').mkdir(parents=True)
            write_calibration(proj / 'calibration' / 'Calib.toml', sc, cams)
            check_calibration(proj / 'calibration' / 'Calib.toml', sc, cams)
            write_json(proj / 'pose', snaps, cams, ticks)
            make_config(proj / 'Config.toml', proj, multi, rate)
            t_pipe, t_ik, filt, ik_out = run_segment(proj, rate, ik)
            sec += t_pipe
            sec_ik += t_pipe + t_ik
            for out, persons in ((frames_out, filt), (frames_ik, ik_out)):
                for n, fr, joints in persons:
                    for f, j in zip(fr, joints):
                        if np.isfinite(j).any():
                            out[ticks[f]].append((n, j))
    C.save_result(a.scene, 'pose2sim', a.net, a.kind, a.cameras, frames_out, sec)
    if ik:
        C.save_result(a.scene, 'pose2sim_ik', a.net, a.kind, a.cameras, frames_ik, sec_ik)
    print('pose2sim %s %s cams=%s ticks=%d multi_person=%s rate=%d seconds=%.1f' % (a.scene, a.net, a.cameras, T, multi, rate, sec),
          flush=True)


if __name__ == '__main__':
    main()
