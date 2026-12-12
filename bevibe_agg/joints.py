"""Joint sets: the 18-point output format (old node / Kafka `con`) and the Halpe26 keypoints of the new edge node."""
import numpy as np

# Order of the old node's continuousState and of the aggregator's `con` output (util/constant.py: Joints).
LEGACY_PARTS = ['nose', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle',
                'right_ankle', 'neck', 'mid_shoulders', 'mid_hips']
N_JOINTS = len(LEGACY_PARTS)
J = {n: i for i, n in enumerate(LEGACY_PARTS)}

# Derived joints: midpoints of a pair, like the edge node does for the old format.
MIDPOINTS = {'mid_shoulders': ('left_shoulder', 'right_shoulder'), 'mid_hips': ('left_hip', 'right_hip')}

# Joints used to associate people (torso first: the most stable ones).
TORSO = [J[n] for n in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip', 'neck', 'mid_shoulders',
                        'mid_hips')]

# Left/right pairs, to detect a person seen mirrored by one camera.
LR_PAIRS = [(J['left_' + n], J['right_' + n]) for n in ('ear', 'shoulder', 'elbow', 'wrist', 'hip', 'knee', 'ankle')]


def fill_midpoints(xyz: np.ndarray, conf: np.ndarray) -> None:
    """In place: mid_shoulders/mid_hips from their pair when both are known (confidence = the lower one)."""
    for name, (a, b) in MIDPOINTS.items():
        i, ia, ib = J[name], J[a], J[b]
        if conf[ia] > 0 and conf[ib] > 0:
            xyz[i] = (xyz[ia] + xyz[ib]) / 2
            conf[i] = min(conf[ia], conf[ib])
        else:
            xyz[i] = np.nan
            conf[i] = 0.0


# Keypoints of the smplx stream that are not output but are fused for the SMPL-X fit (smplx_fit.py): the eyes turn
# the head, toes and heels turn the feet.
EXTRA = ['left_eye', 'right_eye', 'left_big_toe', 'right_big_toe', 'left_small_toe', 'right_small_toe', 'left_heel',
         'right_heel']
N_EXTRA = len(EXTRA)
EXTRA_LR = [(EXTRA.index('left_' + n), EXTRA.index('right_' + n)) for n in ('eye', 'big_toe', 'small_toe', 'heel')]


def fill_midpoints_many(xyz: np.ndarray, conf: np.ndarray) -> None:
    """fill_midpoints on (P, 18, 3) / (P, 18), in place."""
    for name, (a, b) in MIDPOINTS.items():
        i, ia, ib = J[name], J[a], J[b]
        both = (conf[:, ia] > 0) & (conf[:, ib] > 0)
        xyz[:, i] = np.where(both[:, None], (xyz[:, ia] + xyz[:, ib]) / 2, np.nan)
        conf[:, i] = np.where(both, np.minimum(conf[:, ia], conf[:, ib]), 0.0)


def keypoint_index(keypoint_names, parts=LEGACY_PARTS) -> np.ndarray:
    """For each joint of `parts`, the index of the same-named keypoint in `keypoint_names`, or -1."""
    names = list(keypoint_names)
    return np.array([names.index(n) if n in names else -1 for n in parts])


# Halpe26 order of the new edge node, used when <topic>/meta has not been received yet.
HALPE26 = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow',
           'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee',
           'left_ankle', 'right_ankle', 'head', 'neck', 'hip', 'left_big_toe', 'right_big_toe', 'left_small_toe',
           'right_small_toe', 'left_heel', 'right_heel']
