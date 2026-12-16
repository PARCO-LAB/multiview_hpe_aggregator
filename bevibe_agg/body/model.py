"""Biomechanical model for the skeleton fit (fit.py), on the 22-joint SMPL-X body tree.

- ROOT has free rotation and translation, bone lengths follow the fitted shape, and feet and wrists are FIXED.
  AXES joints cover the spine, neck/head, hips, knees, ankles and elbows. Their coordinates follow the OpenSim
  CustomJoint convention:
  R = Rot(a1, q1) Rot(a2, q2) Rot(a3, q3). Coordinate ranges come from COMETH's `bsm.osim`. Lumbar and thoracic
  coordinates are combined and divided over spine1–3; neck/head coordinates are shared over those two joints.
  Hips use flexion, adduction and rotation; knees use flexion; ankles use dorsiflexion and subtalar rotation;
  elbows use flexion.
- Clavicles and shoulders are BALL joints. Their limits constrain the child bone's direction and its twist about
  the bone, avoiding Euler-angle singularities.
- Speed limits follow COMETH: BSM coordinates use `QDOT_*_BOUND`, and root and shoulder speeds use COMETH's
  corresponding limits. Coordinates frozen in COMETH receive a minimum speed; acceleration limits are
  `ACC_FACTOR` times the speed limits. The fit also uses joint limits and capsule self-collision.

SMPL-X local frames are aligned with the rest-pose model axes (x: body left, y: up, z: forward). BSM ranges and
solver angles are in radians; the collar and shoulder limits are listed in degrees and converted to radians.
"""
from dataclasses import dataclass

import numpy as np

from ..joints import EXTRA, LEGACY_PARTS

NJ = 22  # SMPL-X body joints
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
(PELVIS, L_HIP, R_HIP, SPINE1, L_KNEE, R_KNEE, SPINE2, L_ANKLE, R_ANKLE, SPINE3, L_FOOT, R_FOOT, NECK, L_COLLAR,
 R_COLLAR, HEAD, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST) = range(NJ)

FIXED, BALL, AXES, ROOT = 0, 1, 2, 3
HINGE = AXES   # a hinge is an AXES joint with one axis

# BSM (the biomechanical skeleton of COMETH, COMETH/COMETH/bsm.osim) coordinates used here: range (rad, from the
# .osim) and maximum speed (rad/s, COMETH_parameters.QDOT_*_BOUND, "acquired from BSM dataset"; max of |lower|,
# |upper| over both sides). COMETH freezes the coordinates with speed 0 (no keypoint measures them); here they get
# VEL_FLOOR, because the Halpe26 keypoints (head, feet) do measure them.
BSM = {
    'hip_flexion': ((-0.5236, 2.0944), 1.95), 'hip_adduction': ((-0.8727, 0.5236), 0.57),
    'hip_rotation': ((-0.6981, 0.6981), 0.61), 'knee_angle': ((0.0, 2.9), 2.23),
    'ankle_angle': ((-0.6981, 0.5236), 0.0), 'subtalar_angle': ((-0.3491, 0.3491), 0.0),
    'lumbar_bending': ((-1.13, 1.13), 0.49), 'lumbar_extension': ((-1.13, 0.524), 0.0),
    'lumbar_twist': ((-0.26, 0.26), 0.32),
    'thorax_bending': ((-0.52, 0.52), 0.37), 'thorax_extension': ((-0.45, 0.36), 0.0),
    'thorax_twist': ((-0.82, 0.82), 0.29),
    'head_bending': ((-1.01, 1.01), 0.0), 'head_extension': ((-1.09, 1.09), 0.0), 'head_twist': ((-1.44, 1.44), 0.0),
    'elbow_flexion': ((0.0, 2.2689), 1.47),
}
VEL_FLOOR = 1.0   # rad/s, coordinates that COMETH freezes (speed 0 in its table)


def _bsm(*names, share=1):
    """Range and speed of a coordinate made of the BSM coordinates `names` in series (lumbar + thorax), split over
    `share` SMPL-X joints that share it (spine: 3, neck: 2)."""
    lo = sum(BSM[n][0][0] for n in names) / share
    hi = sum(BSM[n][0][1] for n in names) / share
    v = sum(BSM[n][1] if BSM[n][1] > 0 else VEL_FLOOR / len(names) for n in names)
    return (lo, hi), v / share


# AXES joints: rotation R = Rot(a1, q1) Rot(a2, q2) Rot(a3, q3) in the joint's SMPL-X frame (OpenSim CustomJoint
# convention). SMPL-X axes: x = body left, y = up, z = forward; OpenSim/BSM: X forward, Y up, Z right, so
# BSM X -> +z, Y -> +y, Z -> -x; the left side mirrors adduction and rotation. Each coordinate: (name, axis,
# (lo, hi) rad, max speed rad/s). Signs: flexion/dorsiflexion positive forward/up, adduction positive towards the
# midline, rotation positive internal, extension positive backwards, bending positive to the right.
def _hip(side):
    s = 1.0 if side == 'right' else -1.0
    return [('flexion', (-1.0, 0, 0)) + _bsm('hip_flexion'), ('adduction', (0, 0, s)) + _bsm('hip_adduction'),
            ('rotation', (0, s, 0)) + _bsm('hip_rotation')]


def _ankle(side):
    s = 1.0 if side == 'right' else -1.0
    return [('dorsiflexion', (-1.0, 0, 0)) + _bsm('ankle_angle'), ('subtalar', (0, 0, s)) + _bsm('subtalar_angle')]


SPINE_AXES = [('bending', (0, 0, 1.0)) + _bsm('lumbar_bending', 'thorax_bending', share=3),
              ('extension', (-1.0, 0, 0)) + _bsm('lumbar_extension', 'thorax_extension', share=3),
              ('twist', (0, 1.0, 0)) + _bsm('lumbar_twist', 'thorax_twist', share=3)]
NECK_AXES = [('bending', (0, 0, 1.0)) + _bsm('head_bending', share=2),
             ('extension', (-1.0, 0, 0)) + _bsm('head_extension', share=2),
             ('twist', (0, 1.0, 0)) + _bsm('head_twist', share=2)]

# Degrees of freedom: (name, joints sharing them, kind, AXES coordinates). Root: rotation (3) then translation (3).
DOFS = [
    ('root', [PELVIS], ROOT, None),
    ('spine', [SPINE1, SPINE2, SPINE3], AXES, SPINE_AXES),
    ('neck', [NECK, HEAD], AXES, NECK_AXES),
    ('left_hip', [L_HIP], AXES, _hip('left')), ('right_hip', [R_HIP], AXES, _hip('right')),
    ('left_knee', [L_KNEE], AXES, [('flexion', (1.0, 0, 0)) + _bsm('knee_angle')]),
    ('right_knee', [R_KNEE], AXES, [('flexion', (1.0, 0, 0)) + _bsm('knee_angle')]),
    ('left_ankle', [L_ANKLE], AXES, _ankle('left')), ('right_ankle', [R_ANKLE], AXES, _ankle('right')),
    ('left_collar', [L_COLLAR], BALL, None), ('right_collar', [R_COLLAR], BALL, None),
    ('left_shoulder', [L_SHOULDER], BALL, None), ('right_shoulder', [R_SHOULDER], BALL, None),
    # elbows: arms out, palms down, the hand comes forwards about -y (left) / +y (right), as in smplx/ik.py
    ('left_elbow', [L_ELBOW], AXES, [('flexion', (0, -1.0, 0)) + _bsm('elbow_flexion')]),
    ('right_elbow', [R_ELBOW], AXES, [('flexion', (0, 1.0, 0)) + _bsm('elbow_flexion')]),
]

# Bone of each ball joint whose direction the limits constrain (joint -> child joint).
LIMIT_BONE = {'left_collar': (L_COLLAR, L_SHOULDER), 'right_collar': (R_COLLAR, R_SHOULDER),
              'left_shoulder': (L_SHOULDER, L_ELBOW), 'right_shoulder': (R_SHOULDER, R_ELBOW)}

# Ball-joint limits, degrees (the BSM scapula and glenohumeral coordinates do not map one to one on the SMPL-X
# collar and shoulder, so these stay bone-direction limits). In the frame (b: rest bone direction, f: forward,
# o: outwards = +x on the left, -x on the right):
#   cone: angle between the bone and its rest direction <= value;   f / back: forward / backward tilt <= value
#   out / in: outward / inward tilt <= value;   twist: (min, max) rotation about the bone.
LIMITS = {
    'collar': dict(cone=30, twist=(-15, 15)),
    'shoulder': dict(cone=135, back=60, twist=(-90, 90)),
}

# Maximum speed of the ball joints and the root (rad/s, root translation m/s): COMETH's root (1 rad/s, 2 m/s) and
# shoulder (max of its three coordinates); scapula frozen in COMETH -> a slow collar. Acceleration: ACC_FACTOR times
# the speed (full speed in 1 / ACC_FACTOR s); COMETH has no acceleration limit.
VEL = {'root_rot': 1.0, 'root_pos': 2.0, 'collar': 0.5, 'shoulder': 1.4}
ACC_FACTOR = 20.0

# SMPL-X vertices of the keypoints that are not joints (smplx package vertex_ids['smplx']).
VERTEX = {'nose': 9120, 'left_ear': 6, 'right_ear': 616, 'left_eye': 9448, 'right_eye': 9929,
          'left_big_toe': 5770, 'right_big_toe': 8463, 'left_small_toe': 5780, 'right_small_toe': 8474,
          'left_heel': 8846, 'right_heel': 8635}

# Keypoints = the aggregator's 18 joints then joints.EXTRA (Detection.full() order): the SMPL-X frame each one is
# attached to, and the joint it is at (or a vertex of VERTEX). mid_shoulders / mid_hips are not fitted (-1).
KEYPOINTS = list(LEGACY_PARTS) + list(EXTRA)
_AT_JOINT = {'left_shoulder': L_SHOULDER, 'right_shoulder': R_SHOULDER, 'left_elbow': L_ELBOW, 'right_elbow': R_ELBOW,
             'left_wrist': L_WRIST, 'right_wrist': R_WRIST, 'left_hip': L_HIP, 'right_hip': R_HIP,
             'left_knee': L_KNEE, 'right_knee': R_KNEE, 'left_ankle': L_ANKLE, 'right_ankle': R_ANKLE, 'neck': NECK}
_VERTEX_FRAME = {'nose': HEAD, 'left_ear': HEAD, 'right_ear': HEAD, 'left_eye': HEAD, 'right_eye': HEAD,
                 'left_big_toe': L_ANKLE, 'left_small_toe': L_ANKLE, 'left_heel': L_ANKLE,
                 'right_big_toe': R_ANKLE, 'right_small_toe': R_ANKLE, 'right_heel': R_ANKLE}

# Capsules: (name, frame joint, segment from joint a to joint b of the rest pose (b = None: a sphere at a),
# extension of the segment beyond b as a fraction of a->b, vertex joints whose vertices give the radius).
CAPSULES = [
    ('pelvis', PELVIS, PELVIS, SPINE1, 0.0, [PELVIS]),
    ('belly', SPINE1, SPINE1, SPINE2, 0.0, [SPINE1]),
    ('chest', SPINE2, SPINE2, SPINE3, 0.0, [SPINE2]),
    ('thorax', SPINE3, SPINE3, NECK, 0.0, [SPINE3]),
    ('head', HEAD, HEAD, None, 0.0, [HEAD]),
    ('l_upperarm', L_SHOULDER, L_SHOULDER, L_ELBOW, 0.0, [L_SHOULDER]),
    ('r_upperarm', R_SHOULDER, R_SHOULDER, R_ELBOW, 0.0, [R_SHOULDER]),
    ('l_forearm', L_ELBOW, L_ELBOW, L_WRIST, 0.35, [L_ELBOW, L_WRIST]),
    ('r_forearm', R_ELBOW, R_ELBOW, R_WRIST, 0.35, [R_ELBOW, R_WRIST]),
    ('l_thigh', L_HIP, L_HIP, L_KNEE, 0.0, [L_HIP]),
    ('r_thigh', R_HIP, R_HIP, R_KNEE, 0.0, [R_HIP]),
    ('l_shin', L_KNEE, L_KNEE, L_ANKLE, 0.0, [L_KNEE]),
    ('r_shin', R_KNEE, R_KNEE, R_ANKLE, 0.0, [R_KNEE]),
    ('l_foot', L_ANKLE, L_ANKLE, L_FOOT, 0.5, [L_ANKLE, L_FOOT]),
    ('r_foot', R_ANKLE, R_ANKLE, R_FOOT, 0.5, [R_ANKLE, R_FOOT]),
]
# Pairs that must not interpenetrate (non-adjacent body parts).
_TORSO = ['pelvis', 'belly', 'chest', 'thorax']
COLLISION_PAIRS = (
    [(s + '_forearm', t) for s in 'lr' for t in _TORSO + ['head', 'l_thigh', 'r_thigh']]
    + [(s + '_upperarm', t) for s in 'lr' for t in ['pelvis', 'belly', 'head']]
    + [('l_forearm', 'r_forearm'), ('l_forearm', 'r_upperarm'), ('r_forearm', 'l_upperarm')]
    + [('l_thigh', 'r_thigh'), ('l_shin', 'r_shin'), ('l_thigh', 'r_shin'), ('r_thigh', 'l_shin'),
       ('l_foot', 'r_foot'), ('l_foot', 'r_shin'), ('r_foot', 'l_shin')]
)
RADIUS_PERCENTILE = 40   # of the distance of a part's vertices from its segment: < 50, so touching is allowed


@dataclass
class BodyArrays:
    """Everything the numba solver needs about one person's body (fit.py)."""
    rest: np.ndarray        # (22, 3) rest joints
    kind: np.ndarray        # (22,) FIXED / BALL / AXES / ROOT
    dof: np.ndarray         # (22,) first degree of freedom of the joint (-1: none)
    nax: np.ndarray         # (22,) number of axes of an AXES joint
    axes: np.ndarray        # (22, 3, 3) its axes (row i = axis of coordinate i)
    kp_frame: np.ndarray    # (K,) joint the keypoint is attached to (-1: not fitted)
    kp_off: np.ndarray      # (K, 3) offset from that joint in the rest pose
    cap_frame: np.ndarray   # (C,)
    cap_a: np.ndarray       # (C, 3) segment ends: offsets from the frame joint in the rest pose
    cap_b: np.ndarray
    cap_r: np.ndarray       # (C,)
    pairs: np.ndarray       # (P, 2)
    lim_joint: np.ndarray   # (L,) joint whose rotation the row constrains
    lim_kind: np.ndarray    # (L,) 0: n . d >= c (d = R b); 1: twist about b in [lo, hi]
    lim_b: np.ndarray       # (L, 3) rest bone direction (unit, parent frame = rest frame)
    lim_n: np.ndarray       # (L, 3)
    lim_c: np.ndarray       # (L,)
    lim_lo: np.ndarray      # (L,) twist range (rad)
    lim_hi: np.ndarray
    hinge_lo: np.ndarray    # (22, 3) coordinate ranges of the AXES joints (rad)
    hinge_hi: np.ndarray
    vel: np.ndarray         # (ND,) max |velocity| per dof
    acc: np.ndarray         # (ND,) max |acceleration| per dof


ND = sum(6 if k == ROOT else 3 if k == BALL else len(c) for _, _, k, c in DOFS)


def _group(name):
    for g in ('collar', 'shoulder'):
        if name.endswith(g):
            return g
    return name


class BodyModel:
    """Shape-dependent body arrays from SMPLX_NEUTRAL.npz (licensed: never commit it)."""

    def __init__(self, path: str, num_betas: int = 16):
        data = np.load(path, allow_pickle=True)
        reg = data['J_regressor']
        if reg.dtype == object:
            reg = reg.item()
        reg = np.asarray(reg.todense() if hasattr(reg, 'todense') else reg, dtype=np.float64)[:NJ]
        self.num_betas = num_betas
        v = np.asarray(data['v_template'], dtype=np.float64)
        dirs = np.asarray(data['shapedirs'][:, :, :num_betas], dtype=np.float64)
        self.j_template = reg @ v
        self.j_dirs = np.einsum('jv,vck->jck', reg, dirs)
        ids = np.array([VERTEX[n] for n in VERTEX])
        self.v_names = list(VERTEX)
        self.v_template = v[ids]
        self.v_dirs = dirs[ids]
        # capsule radii from the mean shape (scaled with the person's size in arrays())
        weights = np.asarray(data['weights'], dtype=np.float64)[:, :NJ]
        owner = weights.argmax(1)
        rest = self.j_template
        self.radius0 = []
        for name, frame, a, b, ext, owners in CAPSULES:
            pts = v[np.isin(owner, owners)]
            pa = rest[a]
            pb = pa if b is None else rest[b] + ext * (rest[b] - rest[a])
            self.radius0.append(float(np.percentile(_seg_dist(pts, pa, pb), RADIUS_PERCENTILE)))
        self.radius0 = np.array(self.radius0)
        self.height0 = self._height(rest)
        self._static()

    @staticmethod
    def _height(rest):
        return float(rest[HEAD, 1] - 0.5 * (rest[L_ANKLE, 1] + rest[R_ANKLE, 1]))

    def _static(self):
        """Arrays that do not depend on the shape."""
        kind = np.zeros(NJ, dtype=np.int64)
        dof = np.full(NJ, -1, dtype=np.int64)
        nax = np.zeros(NJ, dtype=np.int64)
        axes = np.zeros((NJ, 3, 3))
        self.hinge_lo = np.zeros((NJ, 3))
        self.hinge_hi = np.zeros((NJ, 3))
        vel = []
        k = 0
        self.dof_names = []
        for name, joints, kd, coords in DOFS:
            n = 6 if kd == ROOT else 3 if kd == BALL else len(coords)
            for j in joints:
                kind[j] = kd
                dof[j] = k
                if kd == AXES:
                    nax[j] = n
                    for i, (_, ax, (lo, hi), _) in enumerate(coords):
                        axes[j, i] = np.asarray(ax, dtype=np.float64) / np.linalg.norm(ax)
                        self.hinge_lo[j, i], self.hinge_hi[j, i] = lo, hi
            if kd == ROOT:
                vel += [VEL['root_rot']] * 3 + [VEL['root_pos']] * 3
                self.dof_names += ['root_rot'] * 3 + ['root_pos'] * 3
            elif kd == BALL:
                vel += [VEL[_group(name)]] * 3
                self.dof_names += [name] * 3
            else:
                vel += [c[3] for c in coords]
                self.dof_names += ['%s_%s' % (name, c[0]) for c in coords]
            k += n
        assert k == ND
        self.kind, self.dof, self.nax, self.axes = kind, dof, nax, axes
        self.vel = np.array(vel)
        self.acc = self.vel * ACC_FACTOR
        self.kp_frame = np.full(len(KEYPOINTS), -1, dtype=np.int64)
        for i, n in enumerate(KEYPOINTS):
            if n in _AT_JOINT:
                self.kp_frame[i] = _AT_JOINT[n]
            elif n in _VERTEX_FRAME:
                self.kp_frame[i] = _VERTEX_FRAME[n]
        names = [c[0] for c in CAPSULES]
        self.pairs = np.array([(names.index(a), names.index(b)) for a, b in COLLISION_PAIRS], dtype=np.int64)
        self.cap_frame = np.array([c[1] for c in CAPSULES], dtype=np.int64)

    def rest_joints(self, betas):
        return self.j_template + self.j_dirs @ np.asarray(betas, dtype=np.float64)[:self.num_betas]

    def _limits(self, rest):
        rows_j, rows_k, rows_b, rows_n, rows_c, rows_lo, rows_hi = [], [], [], [], [], [], []
        for name, (j, child) in LIMIT_BONE.items():
            spec = LIMITS[_group(name)]
            b = rest[child] - rest[j]
            b = b / np.linalg.norm(b)
            out = np.array([-1.0, 0, 0]) if name.startswith('right') else np.array([1.0, 0, 0])
            f = np.array([0.0, 0, 1.0])
            if abs(b @ f) > 0.9:   # a bone pointing forwards (foot): tilt axes not used, cone only
                f = np.array([0.0, 1.0, 0])
            f = f - (f @ b) * b
            f /= np.linalg.norm(f)
            o = out - (out @ b) * b - (out @ f) * f
            o = o / np.linalg.norm(o) if np.linalg.norm(o) > 1e-6 else np.cross(b, f)

            def row(n, c):
                rows_j.append(j)
                rows_k.append(0)
                rows_b.append(b)
                rows_n.append(n)
                rows_c.append(c)
                rows_lo.append(0.0)
                rows_hi.append(0.0)
            if 'cone' in spec:
                row(b, np.cos(np.radians(spec['cone'])))
            # tilt <= a towards axis u: d . u <= sin(a)  ->  (-u) . d >= -sin(a)
            for key, u in (('f', f), ('back', -f), ('out', o), ('inward', -o)):
                if key in spec:
                    row(-u, -np.sin(np.radians(spec[key])))
            lo, hi = spec['twist']
            rows_j.append(j)
            rows_k.append(1)
            rows_b.append(b)
            rows_n.append(np.zeros(3))
            rows_c.append(0.0)
            rows_lo.append(np.radians(lo))
            rows_hi.append(np.radians(hi))
        return rows_j, rows_k, rows_b, rows_n, rows_c, rows_lo, rows_hi

    def arrays(self, betas) -> BodyArrays:
        betas = np.asarray(betas, dtype=np.float64)[:self.num_betas]
        rest = self.rest_joints(betas)
        verts = self.v_template + self.v_dirs @ betas
        kp_off = np.zeros((len(KEYPOINTS), 3))
        for i, n in enumerate(KEYPOINTS):
            if n in _VERTEX_FRAME:
                kp_off[i] = verts[self.v_names.index(n)] - rest[_VERTEX_FRAME[n]]
        cap_a, cap_b = np.zeros((len(CAPSULES), 3)), np.zeros((len(CAPSULES), 3))
        for c, (name, frame, a, b, ext, _) in enumerate(CAPSULES):
            cap_a[c] = rest[a] - rest[frame]
            cap_b[c] = cap_a[c] if b is None else rest[b] + ext * (rest[b] - rest[a]) - rest[frame]
        scale = self._height(rest) / self.height0
        lj, lk, lb, ln, lc, llo, lhi = self._limits(rest)
        return BodyArrays(rest=rest, kind=self.kind, dof=self.dof, nax=self.nax, axes=self.axes, kp_frame=self.kp_frame,
                          kp_off=kp_off, cap_frame=self.cap_frame, cap_a=cap_a, cap_b=cap_b,
                          cap_r=self.radius0 * scale, pairs=self.pairs,
                          lim_joint=np.array(lj, dtype=np.int64), lim_kind=np.array(lk, dtype=np.int64),
                          lim_b=np.array(lb), lim_n=np.array(ln), lim_c=np.array(lc), lim_lo=np.array(llo),
                          lim_hi=np.array(lhi),
                          hinge_lo=self.hinge_lo, hinge_hi=self.hinge_hi, vel=self.vel, acc=self.acc)


def _seg_dist(p, a, b):
    ab = b - a
    L2 = ab @ ab
    if L2 < 1e-12:
        return np.linalg.norm(p - a, axis=1)
    t = np.clip((p - a) @ ab / L2, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)
