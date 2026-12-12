"""SMPL-X skeleton in numpy: rest joints J(betas), forward kinematics and a closed-form IK from 3D keypoints.

Only the joint skeleton is used (no mesh), so no torch/smplx package is needed: this runs on JetPack 4 (Python 3.6).
The IK sets each joint's world rotation so that the rest-pose bone towards its child points at the measured child
keypoint; the twist around the bone comes from a second direction (hip/shoulder line, knee/elbow bending plane,
foot direction, eyes). Joints without measurements keep their previous rotation.
"""
# Copied from mqtt_maeve_cpp bevibe_edge/smplx_ik.py (commit 1a7d3db), the edge node's solver: the aggregator fits the
# same model on the fused keypoints. Keep the two copies in sync. One fix not yet in the edge node: _fraction near
# 180 degrees (see there). ik_batch.py and ik_numba.py are faster versions of KeypointIK.solve: keep them in sync too.
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .skeleton import J, KP, SMPLX_PARENTS

NUM_JOINTS = 55
NUM_BETAS = 16

# SMPL-X local frames are aligned with the model axes in the rest pose (x: body left, y: up, z: forward), so the
# flexion axes are fixed: knees bend the shin backwards about +x, elbows (arms out, palms down) bring the hand
# forwards about -y (left) / +y (right).
KNEE_AXIS = np.array([1.0, 0.0, 0.0])
ELBOW_AXIS = {'left': np.array([0.0, -1.0, 0.0]), 'right': np.array([0.0, 1.0, 0.0])}

# Bones used to fit the shape: (keypoint a, keypoint b) and the SMPL-X joints at the same places.
SHAPE_BONES = [
    (('left_hip', 'right_hip'), ('left_hip', 'right_hip')),
    (('left_shoulder', 'right_shoulder'), ('left_shoulder', 'right_shoulder')),
    (('left_shoulder', 'left_elbow'), ('left_shoulder', 'left_elbow')),
    (('right_shoulder', 'right_elbow'), ('right_shoulder', 'right_elbow')),
    (('left_elbow', 'left_wrist'), ('left_elbow', 'left_wrist')),
    (('right_elbow', 'right_wrist'), ('right_elbow', 'right_wrist')),
    (('left_hip', 'left_knee'), ('left_hip', 'left_knee')),
    (('right_hip', 'right_knee'), ('right_hip', 'right_knee')),
    (('left_knee', 'left_ankle'), ('left_knee', 'left_ankle')),
    (('right_knee', 'right_ankle'), ('right_knee', 'right_ankle')),
]


class SmplxSkeleton:
    """Rest joints J(betas) = J_template + J_dirs @ betas and forward kinematics of the 55 SMPL-X joints."""

    def __init__(self, j_template, j_dirs, parents=SMPLX_PARENTS):
        self.j_template = np.asarray(j_template, dtype=np.float64)          # (55, 3)
        self.j_dirs = np.asarray(j_dirs, dtype=np.float64)                  # (55, 3, B)
        self.parents = list(parents)
        self.num_betas = self.j_dirs.shape[2]

    @classmethod
    def from_npz(cls, path, num_betas=NUM_BETAS):
        """Load SMPLX_NEUTRAL.npz (licensed, from smpl-x.is.tue.mpg.de)."""
        data = np.load(path, allow_pickle=True)
        reg = data['J_regressor']
        if reg.dtype == object:
            reg = reg.item()
        reg = np.asarray(reg.todense() if hasattr(reg, 'todense') else reg, dtype=np.float64)[:NUM_JOINTS]
        j_template = reg @ data['v_template']
        dirs = data['shapedirs'][:, :, :num_betas]
        j_dirs = np.einsum('jv,vck->jck', reg, dirs)
        parents = [int(p) for p in data['kintree_table'][0][:NUM_JOINTS]]
        parents[0] = -1
        if parents != SMPLX_PARENTS:
            raise ValueError(f'{path}: unexpected SMPL-X kinematic tree')
        return cls(j_template, j_dirs, parents)

    def rest_joints(self, betas=None):
        if betas is None:
            return self.j_template.copy()
        b = np.zeros(self.num_betas)
        betas = np.asarray(betas, dtype=np.float64).reshape(-1)[:self.num_betas]
        b[:len(betas)] = betas
        return self.j_template + self.j_dirs @ b

    def forward(self, rotvec, betas=None, transl=None):
        """rotvec (55,3) local axis-angle -> joint positions (55,3) and world rotations (55,3,3)."""
        rest = self.rest_joints(betas)
        local = Rotation.from_rotvec(np.asarray(rotvec, dtype=np.float64).reshape(NUM_JOINTS, 3)).as_matrix()
        world_r = np.empty((NUM_JOINTS, 3, 3))
        pos = np.empty((NUM_JOINTS, 3))
        for j, p in enumerate(self.parents):
            if p < 0:
                world_r[j] = local[j]
                pos[j] = rest[j]
            else:
                world_r[j] = world_r[p] @ local[j]
                pos[j] = pos[p] + world_r[p] @ (rest[j] - rest[p])
        if transl is not None:
            pos = pos + np.asarray(transl, dtype=np.float64)
        return pos, world_r


def _cross(a, b):
    """np.cross is slow on single 3-vectors; this is ~10x faster (the IK calls it thousands of times per frame)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return v / n if n > 1e-9 else None


def _rotmat(axis_unit, angle):
    """Rodrigues: rotation of `angle` about a unit axis."""
    x, y, z = axis_unit
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def _angle(r):
    return math.acos(max(-1.0, min(1.0, (r[0, 0] + r[1, 1] + r[2, 2] - 1.0) / 2.0)))


def frame_from(primary, secondary):
    """Orthonormal frame (columns) with the first axis along `primary` and the second in the primary/secondary
    plane; None if degenerate."""
    a = _unit(primary)
    if a is None or secondary is None:
        return None
    b = secondary - a * np.dot(a, secondary)
    b = _unit(b)
    if b is None:
        return None
    return np.column_stack((a, b, _cross(a, b)))


def align(rest_primary, target_primary, rest_secondary=None, target_secondary=None):
    """World rotation R with R @ rest_primary || target_primary and, when given and not degenerate,
    R @ rest_secondary as close as possible to target_secondary. Otherwise the minimal (swing) rotation."""
    if rest_secondary is not None and target_secondary is not None:
        fr = frame_from(rest_primary, rest_secondary)
        ft = frame_from(target_primary, target_secondary)
        if fr is not None and ft is not None:
            return ft @ fr.T
    a, b = _unit(rest_primary), _unit(target_primary)
    if a is None or b is None:
        return None
    axis = _cross(a, b)
    s, c = math.sqrt(float(np.dot(axis, axis))), float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = _unit(_cross(a, np.array([1.0, 0, 0]))) if abs(a[0]) < 0.9 else _unit(_cross(a, np.array([0, 1.0, 0])))
        return _rotmat(perp, math.pi)
    return _rotmat(axis / s, math.atan2(s, c))


FRACTION_PI_MARGIN = 0.1  # rad; the edge node uses 1e-3 (see _fraction)


def _fraction(r, f):
    """Same axis, f times the angle.

    Differs from the edge node (mqtt_maeve_cpp bevibe_edge/smplx_ik.py, 1a7d3db), which uses the quaternion only
    above pi - 1e-3 and does not normalise the axis: between ~pi - 0.1 and pi - 1e-3 the antisymmetric part of r is so
    small that rounding errors (~1e-6, from the chain products) make the axis non-unit, the result is not a rotation,
    and _fit_chain amplifies it over its iterations (seen on real data: rows of norm 0.75 after 20 iterations; scipy
    hides it at the end by projecting onto a rotation, but the joint positions used inside the IK are wrong)."""
    angle = _angle(r)
    if angle < 1e-9:
        return np.eye(3)
    if angle > math.pi - FRACTION_PI_MARGIN:  # axis from the antisymmetric part is unstable near 180 degrees
        return Rotation.from_rotvec(Rotation.from_matrix(r).as_rotvec() * f).as_matrix()
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return _rotmat(axis / np.linalg.norm(axis), angle * f)


class KeypointIK:
    """Closed-form SMPL-X body pose from Halpe26 3D keypoints (camera frame, metres)."""

    CHAIN_ITERS = 20
    COLLAR_MAX = math.radians(30.0)
    BEND_MIN_DEG = 20.0   # below this the elbow/knee is "straight" and its bending plane is not trusted

    def __init__(self, skeleton):
        self.sk = skeleton

    def solve(self, kp, valid, betas, prev_local=None):
        """kp (26,3), valid (26,) bool. Returns (local rotvec (55,3), pelvis position (3,)) or None when the
        hips are not measured."""
        sk = self.sk
        rest = sk.rest_joints(betas)
        local = np.zeros((NUM_JOINTS, 3, 3))
        local[:] = np.eye(3)
        if prev_local is not None:
            local[:] = Rotation.from_rotvec(np.asarray(prev_local).reshape(NUM_JOINTS, 3)).as_matrix()
        world = np.empty_like(local)

        def p(name):
            return kp[KP[name]] if valid[KP[name]] else None

        def mid(a, b):
            pa, pb = p(a), p(b)
            return None if pa is None or pb is None else 0.5 * (pa + pb)

        def diff(a, b):
            return None if a is None or b is None else a - b

        def r(name):
            return rest[J[name]]

        lhip, rhip = p('left_hip'), p('right_hip')
        if lhip is None or rhip is None:
            return None
        hip_mid = 0.5 * (lhip + rhip)
        neck = p('neck') if p('neck') is not None else mid('left_shoulder', 'right_shoulder')
        rest_hip_mid = 0.5 * (r('left_hip') + r('right_hip'))
        rest_left = r('left_hip') - r('right_hip')
        rest_up = r('neck') - rest_hip_mid
        rest_fwd = _cross(rest_left, rest_up)

        # Pelvis: hip line exact, trunk direction for the tilt.
        up = diff(neck, hip_mid)
        g0 = align(rest_left, lhip - rhip, rest_up, up)
        if g0 is None:
            return None
        local[0] = g0
        world[0] = g0
        pelvis = hip_mid + g0 @ (rest[0] - rest_hip_mid)

        def set_world(j, g):
            """Store the world rotation g of joint j as a local rotation (keeps the previous one if g is None)."""
            pj = sk.parents[j]
            if g is not None:
                local[j] = world[pj].T @ g
            world[j] = world[pj] @ local[j]

        def solve_joint(j, rest_bone, target, rest_hint=None, hint=None):
            """Point joint j's bone at target: full frame with a twist hint, else the smallest rotation from its
            current (previous-frame) orientation, so the twist does not jump."""
            if target is None:
                set_world(j, None)
                return
            g = align(rest_bone, target, rest_hint, hint) if hint is not None else None
            if g is None:
                g_cur = world[sk.parents[j]] @ local[j]
                swing = align(g_cur @ rest_bone, target)
                g = None if swing is None else swing @ g_cur
            set_world(j, g)

        # Spine (3 joints share the trunk rotation): neck direction exact, shoulder line for the twist.
        sh_left = diff(p('left_shoulder'), p('right_shoulder'))
        spine = [J['spine1'], J['spine2'], J['spine3']]
        g_trunk = align(rest_up, up, r('left_shoulder') - r('right_shoulder'), sh_left) if up is not None else None
        if g_trunk is not None:
            rel = self._fit_chain(world[0], pelvis, 0, spine, rest, world[0].T @ g_trunk,
                                  [r('neck'), r('left_shoulder'), r('right_shoulder')],
                                  lambda q: (q[0] - hip_mid, q[1] - q[2], up, sh_left))
            for j in spine:
                local[j] = rel
                world[j] = world[sk.parents[j]] @ local[j]
        else:
            for j in spine:
                set_world(j, None)
        spine3_pos = self._chain_end(world[0], pelvis, 0, spine, rest, [local[j] for j in spine])[0]

        def fk(j):
            """Position of joint j from the rotations solved so far (its ancestors must be final)."""
            chain = []
            while j > 0:
                chain.append(j)
                j = sk.parents[j]
            pos = pelvis
            for c in reversed(chain):
                pos = pos + world[sk.parents[c]] @ (rest[c] - rest[sk.parents[c]])
            return pos

        def limb(top, mid_j, end, axis, p_mid, p_end, rest_hint=None, hint=None):
            """Upper bone from the model's own `top` joint to the measured middle keypoint, lower bone from where the
            middle joint lands to the measured end keypoint: anchoring every bone on the model joints keeps
            offsets (pelvis/spine ambiguity, bone lengths) from piling up along the limb."""
            top_pos = fk(top)
            upper = None if p_mid is None else p_mid - top_pos
            lower = None
            if p_end is not None:
                u = _unit(upper) if upper is not None else None
                start = p_mid if u is None else top_pos + u * np.linalg.norm(rest[mid_j] - rest[top])
                lower = None if start is None else p_end - start
            if not self._solve_hinge(top, mid_j, end, axis, upper, lower, rest, local, world):
                solve_joint(top, rest[mid_j] - rest[top], upper, rest_hint, hint)
                solve_joint(mid_j, rest[end] - rest[mid_j], None if p_end is None else p_end - fk(mid_j))

        # Legs: thigh exact, knee as a hinge (or foot direction for the twist when straight); shin; foot.
        for s in ('left', 'right'):
            hip, knee, ankle = J[s + '_hip'], J[s + '_knee'], J[s + '_ankle']
            pa = p(s + '_ankle')
            toe = mid(s + '_big_toe', s + '_small_toe')
            hint = rest_hint = None
            if toe is not None and p(s + '_heel') is not None:
                hint, rest_hint = toe - p(s + '_heel'), rest_fwd
            limb(hip, knee, ankle, KNEE_AXIS, p(s + '_knee'), pa, rest_hint, hint)
            foot = J[s + '_foot']
            solve_joint(ankle, rest[foot] - rest[ankle], None if toe is None else toe - fk(ankle))
            set_world(foot, None)

        # Neck and head (half each): eye line exact, eyes above the neck for the nod.
        eyes_left = diff(p('left_eye'), p('right_eye'))
        eyes_mid = mid('left_eye', 'right_eye')
        rest_eyes_mid = 0.5 * (r('left_eye_smplhf') + r('right_eye_smplhf'))
        g9 = world[J['spine3']]
        neck_pos = spine3_pos + g9 @ (r('neck') - r('spine3'))
        g_head = None
        if eyes_left is not None and neck is not None:
            g_head = align(r('left_eye_smplhf') - r('right_eye_smplhf'), eyes_left,
                           rest_eyes_mid - r('neck'), eyes_mid - neck)
        if g_head is not None:
            rel = self._fit_chain(g9, spine3_pos, J['spine3'], [J['neck'], J['head']], rest, g9.T @ g_head,
                                  [r('left_eye_smplhf'), r('right_eye_smplhf')],
                                  lambda q: (q[0] - q[1], 0.5 * (q[0] + q[1]) - neck_pos, eyes_left, eyes_mid - neck))
            for j in (J['neck'], J['head']):
                local[j] = rel
                world[j] = world[sk.parents[j]] @ local[j]
        else:
            set_world(J['neck'], None)
            set_world(J['head'], None)

        # Arms: the collar brings the shoulder joint towards the measured shoulder (shrug, limited), then the arm
        # as a hinge anchored on it.
        for s in ('left', 'right'):
            collar, sho, elb, wri = J[s + '_collar'], J[s + '_shoulder'], J[s + '_elbow'], J[s + '_wrist']
            local[collar] = np.eye(3)
            world[collar] = world[sk.parents[collar]]
            p_sho = p(s + '_shoulder')
            if p_sho is not None:
                swing = align(world[collar] @ (rest[sho] - rest[collar]), p_sho - fk(collar))
                if swing is not None:
                    if _angle(swing) > self.COLLAR_MAX:
                        swing = _fraction(swing, self.COLLAR_MAX / _angle(swing))
                    set_world(collar, swing @ world[collar])
            limb(sho, elb, wri, ELBOW_AXIS[s], p(s + '_elbow'), p(s + '_wrist'))
            set_world(wri, None)

        # Not observed: keep (jaw, eyes, fingers).
        for j in range(NUM_JOINTS):
            if j in (J['jaw'], J['left_eye_smplhf'], J['right_eye_smplhf']) or j >= 25:
                world[j] = world[sk.parents[j]] @ local[j]

        return Rotation.from_matrix(local).as_rotvec(), pelvis

    @staticmethod
    def _chain_end(g_base, p_base, base, chain, rest, locals_):
        """Position and world rotation of the last joint of `chain` (children of `base`) by forward kinematics."""
        p, g, prev = p_base, g_base, base
        for j, loc in zip(chain, locals_):
            p = p + g @ (rest[j] - rest[prev])
            g = g @ loc
            prev = j
        return p, g

    def _fit_chain(self, g_base, p_base, base, chain, rest, total, attached, directions):
        """Split the rotation `total` (relative to the base joint) equally over `chain`, then correct it until the
        directions measured on points attached to the last joint match: since the chain bends at several joints,
        one rotation of the whole segment is only a first guess. Converges in a few iterations."""
        n = len(chain)
        rel = _fraction(total, 1.0 / n)
        last = chain[-1]
        for _ in range(self.CHAIN_ITERS):
            p, g = self._chain_end(g_base, p_base, base, chain, rest, [rel] * n)
            fk_primary, fk_secondary, primary, secondary = directions([p + g @ (x - rest[last]) for x in attached])
            c = align(fk_primary, primary, fk_secondary, secondary)
            if c is None:
                break
            rel = _fraction(g_base.T @ c @ g, 1.0 / n)
            if _angle(c) < 1e-4:
                break
        return rel

    def _solve_hinge(self, top, mid, end, axis, upper, lower, rest, local, world):
        """Upper joint `top` (hip/shoulder) and hinge joint `mid` (knee/elbow, rotating about `axis` of the rest
        frame) such that the bones point at the measured `upper` and `lower` directions. The twist of the upper
        joint is the one that makes the lower bone reachable by a pure hinge rotation (closed form). Returns False
        when not measured or nearly straight (twist undetermined)."""
        if upper is None or lower is None:
            return False
        uu, ll = _unit(upper), _unit(lower)
        if uu is None or ll is None or np.degrees(np.arccos(np.clip(np.dot(uu, ll), -1, 1))) < self.BEND_MIN_DEG:
            return False
        u_rest, s_rest = rest[mid] - rest[top], _unit(rest[end] - rest[mid])
        g0 = align(u_rest, uu)
        a0 = g0 @ axis
        a_par = uu * np.dot(uu, a0)
        a_perp = a0 - a_par
        # dot(R_uu(psi) a0, ll) must equal dot(axis, s_rest) (the angle to the hinge axis does not change)
        k_a, k_b = np.dot(a_perp, ll), np.dot(_cross(uu, a_perp), ll)
        rad = np.hypot(k_a, k_b)
        if rad < 1e-6:
            return False
        d = np.clip((np.dot(axis, s_rest) - np.dot(a_par, ll)) / rad, -1.0, 1.0)
        base, spread = np.arctan2(k_b, k_a), np.arccos(d)
        # Two twists reach the measured points. Prefer flexion over hyper-extension, then the one closest to the
        # current (previous-frame) rotation of the upper joint, which keeps the choice stable over time.
        parent_world = world[self.sk.parents[top]]
        best = None
        for psi in (base + spread, base - spread):
            g = _rotmat(uu, psi) @ g0
            target = g.T @ ll                                 # lower bone in the rest frame of the hinge
            v0 = s_rest - axis * np.dot(axis, s_rest)
            v1 = target - axis * np.dot(axis, target)
            theta = math.atan2(np.dot(axis, _cross(v0, v1)), np.dot(v0, v1))
            score = (theta <= 0, _angle(local[top].T @ (parent_world.T @ g)))
            if best is None or score < best[0]:
                best = (score, g, theta)
        _, g, theta = best
        local[top] = world[self.sk.parents[top]].T @ g
        world[top] = g
        local[mid] = _rotmat(axis, theta)
        world[mid] = g @ local[mid]
        return True


def fit_betas(skeleton, bone_lengths, prior=None, iters=10, reg=0.05, num=10):
    """Shape (first `num` betas) whose rest bones match measured lengths {bone index in SHAPE_BONES: metres}."""
    betas = np.zeros(skeleton.num_betas) if prior is None else np.array(prior, dtype=np.float64)
    pairs = [(J[a], J[b]) for _kp, (a, b) in SHAPE_BONES]
    idx = sorted(bone_lengths)
    if not idx:
        return betas
    target = np.array([bone_lengths[i] for i in idx])
    for _ in range(iters):
        rest = skeleton.rest_joints(betas)
        res, jac = [], []
        for k, i in enumerate(idx):
            a, b = pairs[i]
            d = rest[a] - rest[b]
            n = np.linalg.norm(d)
            res.append(n - target[k])
            jac.append((d / max(n, 1e-9)) @ (skeleton.j_dirs[a, :, :num] - skeleton.j_dirs[b, :, :num]))
        res, jac = np.array(res), np.array(jac)
        h = jac.T @ jac + reg * np.eye(num)
        g = jac.T @ res + reg * betas[:num]
        step = np.linalg.solve(h, g)
        betas[:num] -= step
        if np.abs(step).max() < 1e-4:
            break
    betas[:num] = np.clip(betas[:num], -3.0, 3.0)
    return betas
