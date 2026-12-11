"""Keypoint layouts and the SMPL-X kinematic tree (first 55 joints)."""
# Copied unchanged from mqtt_maeve_cpp bevibe_edge/skeleton.py (commit 1a7d3db), the edge node's solver: the aggregator fits the
# same model on the fused keypoints. Keep the two copies in sync.

HALPE26 = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder', 'left_elbow',
           'right_elbow', 'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee', 'right_knee',
           'left_ankle', 'right_ankle', 'head', 'neck', 'hip', 'left_big_toe', 'right_big_toe', 'left_small_toe',
           'right_small_toe', 'left_heel', 'right_heel']
KP = {n: i for i, n in enumerate(HALPE26)}

SMPLX_JOINTS = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle',
    'spine3', 'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplhf',
    'right_eye_smplhf',
    'left_index1', 'left_index2', 'left_index3', 'left_middle1', 'left_middle2', 'left_middle3', 'left_pinky1',
    'left_pinky2', 'left_pinky3', 'left_ring1', 'left_ring2', 'left_ring3', 'left_thumb1', 'left_thumb2',
    'left_thumb3',
    'right_index1', 'right_index2', 'right_index3', 'right_middle1', 'right_middle2', 'right_middle3',
    'right_pinky1', 'right_pinky2', 'right_pinky3', 'right_ring1', 'right_ring2', 'right_ring3', 'right_thumb1',
    'right_thumb2', 'right_thumb3',
]
J = {n: i for i, n in enumerate(SMPLX_JOINTS)}

# Parent of each of the 55 SMPL-X joints (kintree_table of SMPLX_*.npz).
SMPLX_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15,
                 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
                 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53]

# Halpe26 keypoint -> SMPL-X joint at (roughly) the same anatomical location; used for bone lengths and tests.
HALPE_TO_SMPLX = {'left_hip': 'left_hip', 'right_hip': 'right_hip', 'left_knee': 'left_knee',
                  'right_knee': 'right_knee', 'left_ankle': 'left_ankle', 'right_ankle': 'right_ankle',
                  'neck': 'neck', 'left_shoulder': 'left_shoulder', 'right_shoulder': 'right_shoulder',
                  'left_elbow': 'left_elbow', 'right_elbow': 'right_elbow', 'left_wrist': 'left_wrist',
                  'right_wrist': 'right_wrist', 'left_eye': 'left_eye_smplhf', 'right_eye': 'right_eye_smplhf'}

# Layout of PersonEstimate.rotvec (Multi-HMR order, 53 rotations) in terms of SMPL-X joint indices.
ROTVEC53_FROM_SMPLX55 = [0] + list(range(1, 22)) + list(range(25, 40)) + list(range(40, 55)) + [22]
