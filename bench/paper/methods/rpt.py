"""RapidPoseTriangulation (Bermuth, Poeppel, Reif, arXiv:2503.21692): triangulation and tracking of the 2D detections.

The C++ code of https://gitlab.com/Percipiote/RapidPoseTriangulation (commit 831820791060065bf32bfce727ef64965304afc1,
LGPL-3.0) is built outside the repo, in ~/.cache/paper/rpt. Only its triangulation and tracking are used, through its SWIG
module (extras/swig). Its 2D detectors (ONNX) are not used: our detections are the input.
Local change to that SWIG interface, not upstream (kept in ~/.cache/paper/rpt/swig_tracker.patch): the tracker is not
exported by RPT, so rpt.i wraps its PoseTracker in a %inline class (PoseTrackerPy) that only changes the types.

Build, once (no sudo):
    uv venv --python /usr/bin/python3 ~/.cache/paper/rpt/.venv && uv pip install --python ~/.cache/paper/rpt/.venv/bin/python numpy swig
    cd ~/.cache/paper/rpt/extras/swig && PATH=~/.cache/paper/rpt/.venv/bin:$PATH make all    # writes rpt.py and _rpt.so

Run (RPT_DIR overrides the folder of the module):
    ~/.cache/paper/rpt/.venv/bin/python bench/paper/methods/rpt.py <scene> --net yolo26s --kind 2d [--cameras k6+k8] [--max-ticks N]

Conventions (checked with a synthetic skeleton projected through the real calibration of dev_haggling):
- RPT's camera T is the CENTRE of the camera, and its R is camera -> world (its code uses R^T: x_cam = R^T (X - T)). So
  camera.R = E[:3, :3] (E is camera -> world, its third column is the optical axis) and camera.T = Scene.centers: the same
  projection as Scene.P, which is K [E[:3,:3]^T | -E[:3,:3]^T C].
- K as given, DC = 0 (the pixels are already undistorted), pinhole, width and height from the scene size.
- 2D: [views][persons][joints][u, v, confidence] in COCO order, renamed to RPT's joint names. A joint not seen is
  (0, 0, 0): RPT ignores joints with confidence <= its threshold. RPT needs the 20-name layout of its examples (COCO-17
  plus hip_middle, shoulder_middle, head): with 17 names add_extra_joints reads out of bounds (heap overflow, found with
  AddressSanitizer). The three extras are passed as not seen; RPT derives head from the ears itself. RPT indexes the
  first person of every view, so a view with no detection gets one all-zero person.
- Output: the 12 joints of common.JOINTS (COCO[5:]). A joint with score <= 0 is NaN; the other joints are kept as RPT gives
  them, including those it completes from neighbours (add_missing_joints, part of the method).

Parameters (the authors' own, from scripts/test_skelda_dataset.py, entry "panoptic": the closest dataset, five Kinects):
- min_match_score = 0.95, min_group_size = 1 (Panoptic entry).
- max_movement_speed = 3.0 m/s: the authors' default (2.0 m/s hand speed, EN ISO 13855, times 1.5).
- max_track_distance = 0.3 + max_movement_speed / fps: the authors' rule (0.3 m for an A4 sheet between two people, plus the
  distance a person can move between two processed frames). Here fps = 15 (the ticks of the scene, from scene.t), so
  0.3 + 3.0 / 15 = 0.5 m. The authors' Panoptic entry gives 0.6 m because it processes 10 frames per second.
- Not used: min_bbox_score, min_bbox_area, batch_poses. They are thresholds of RPT's own 2D detector, which is not run; our
  detections go in whole.

Room (chosen from the camera calibration only, never from the ground truth, the same rule for every scene):
- x and y: the box of the centres of ALL the cameras of the scene, each side extended by ROOM_MARGIN = 1 m. Where the
  cameras are all on one side (OpenCap) the person would stay out: the box also contains the point that they look at (the
  closest to their optical axes) with VIEW_MARGIN = 2 m around it. Nothing changes where they are all around the person.
- z: from the floor (z = 0, as in the authors' Panoptic room, which spans z from 0 to 2.4) minus ROOM_MARGIN, up to the
  highest camera plus ROOM_MARGIN.
- All the cameras of the scene are used for the room, also with --cameras: the room is a property of the studio, not
  of the subset.

Tracking is on (the identities are needed). A new segment resets the triangulator and the tracker, as the authors do when
the scene changes. The tracker emits a track also when it was not observed on this tick, if it has history (its design).

The license of RPT (LGPL-3.0) allows its use; nothing of it is copied into the repo.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                    # bench/paper, for common.py
import common as C  # noqa: E402

RPT_DIR = os.environ.get('RPT_DIR', os.path.expanduser('~/.cache/paper/rpt/extras/swig'))
sys.path.insert(0, RPT_DIR)                                  # first: this file is also called rpt.py
import rpt as R  # noqa: E402  (the SWIG module of RPT)
assert os.path.dirname(os.path.abspath(R.__file__)) == os.path.abspath(RPT_DIR), 'RPT module not found in RPT_DIR'

MIN_MATCH_SCORE, MIN_GROUP_SIZE = 0.95, 1                    # Panoptic entry of the authors
MAX_MOVEMENT_SPEED = 2.0 * 1.5                               # m/s, authors' default
TRACK_SLACK = 0.3                                            # m, authors' default
ROOM_MARGIN = 1.0                                            # m, see the header
VIEW_MARGIN = 2.0                                            # m, see the header
RPT_JOINTS = ['nose', 'eye_left', 'eye_right', 'ear_left', 'ear_right', 'shoulder_left', 'shoulder_right', 'elbow_left',
              'elbow_right', 'wrist_left', 'wrist_right', 'hip_left', 'hip_right', 'knee_left', 'knee_right',
              'ankle_left', 'ankle_right', 'hip_middle', 'shoulder_middle', 'head']   # RPT's names: COCO, then 3 extras
N_EXTRA = 3        # RPT needs the 20 names (add_extra_joints reads 'head'), our detections have COCO-17: extras not seen
OUT = list(range(5, 17))                                     # COCO[5:] == common.JOINTS, the 12 joints we score


def rpt_cameras(scene, cams):
    out = []
    for c in cams:
        out.append({'name': scene.cameras[c], 'K': scene.K[c].tolist(), 'DC': [0.0] * 5,
                    'R': scene.E[c, :3, :3].tolist(), 'T': scene.centers[c].reshape(3, 1).tolist(),
                    'width': int(round(scene.size[c][0])), 'height': int(round(scene.size[c][1])), 'type': 'pinhole'})
    return R.convert_cameras(out)


def room(scene):
    """[room_size, room_center] from the cameras of the scene only (see the header)."""
    c, axis = scene.centers, scene.E[:, :3, 2]
    across = np.eye(3) - axis[:, :, None] * axis[:, None, :]
    view = np.linalg.solve(across.sum(0), np.einsum('cij,cj->i', across, c))[:2]
    low, high = c[:, :2].min(0), c[:, :2].max(0)
    if (view < low).any() or (view > high).any() or min(view - low) < ROOM_MARGIN or min(high - view) < ROOM_MARGIN:
        low, high = np.minimum(low, view - VIEW_MARGIN + ROOM_MARGIN), np.maximum(high, view + VIEW_MARGIN - ROOM_MARGIN)
    lo = np.array([*(low - ROOM_MARGIN), -ROOM_MARGIN])
    hi = np.array([*(high + ROOM_MARGIN), c[:, 2].max() + ROOM_MARGIN])
    return [(hi - lo).tolist(), ((hi + lo) / 2).tolist()]


def views_2d(snap, cams):
    views = []
    for c in cams:
        p = np.array(snap[c], float).reshape(-1, 17, 3)
        p[~np.isfinite(p).all(-1)] = 0.0                     # not seen: (0, 0, 0), ignored by RPT
        p = np.concatenate([p, np.zeros((len(p), N_EXTRA, 3))], 1)
        if not len(p):
            p = np.zeros((1, 17 + N_EXTRA, 3))               # RPT reads the first person of every view
        views.append(p.tolist())
    return views


def to_frame(tracked):
    """tracked: per track, rows (track id, 0, 0, 0), then the joints of the refined pose (RPT_JOINTS order)."""
    frame = []
    for track in tracked:
        track = np.array(track, float).reshape(-1, 4)
        tid, p = int(track[0, 0]), track[1:][OUT]
        xyz = p[:, :3].copy()
        ok = (p[:, 3] > 0) & np.isfinite(xyz).all(-1)
        xyz[~ok] = np.nan
        if ok.any():
            frame.append((int(tid), xyz))
    return frame


def run(scene, net, cameras, cams, max_ticks):
    fps = 1000.0 / float(np.median(np.diff(scene.t)))
    tri = R.Triangulator(MIN_MATCH_SCORE, MIN_GROUP_SIZE)
    tracker = R.PoseTrackerPy(MAX_MOVEMENT_SPEED, TRACK_SLACK + MAX_MOVEMENT_SPEED / fps)
    rcams, roomp = rpt_cameras(scene, cams), room(scene)
    snaps = scene.snapshots(net, '2d', cameras)
    T = len(scene) if max_ticks is None else min(max_ticks, len(scene))
    frames, seconds = [], 0.0
    for t in range(T):
        if t and scene.segment[t] != scene.segment[t - 1]:
            tri.reset()
            tracker.reset()
        views = views_2d(snaps[t], cams)
        t0 = time.perf_counter()
        poses = tri.triangulate_poses(views, rcams, roomp, RPT_JOINTS)
        tracked = tracker.track_poses(poses, RPT_JOINTS, t / fps)
        seconds += time.perf_counter() - t0
        frames.append(to_frame(tracked))
    return frames, seconds, T


def main():
    ap = argparse.ArgumentParser(description='RapidPoseTriangulation: triangulation and tracking of 2D detections')
    ap.add_argument('scene')
    ap.add_argument('--net', required=True)
    ap.add_argument('--kind', default='2d', choices=['2d', '3d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--max-ticks', type=int, default=None)
    a = ap.parse_args()
    if a.kind != '2d':
        sys.exit('rpt: not applicable to --kind %s, RPT triangulates 2D detections (use --kind 2d)' % a.kind)
    scene = C.Scene(a.scene)
    cams = scene.camera_subset(a.cameras)
    frames, seconds, T = run(scene, a.net, a.cameras, cams, a.max_ticks)
    # a partial run (--max-ticks) gets its own label, so that it never overwrites the full result
    label = a.cameras if a.max_ticks is None else '%s_t%d' % (a.cameras, a.max_ticks)
    C.save_result(a.scene, 'rpt', a.net, a.kind, label, frames, seconds)
    print('rpt %s %s %s cameras=%s ticks=%d time=%.2f s (%.2f ms/tick) -> %s' % (
        a.scene, a.net, a.kind, a.cameras, T, seconds, 1000 * seconds / max(T, 1),
        C.result_path(a.scene, 'rpt', a.net, a.kind, label)))


if __name__ == '__main__':
    main()
