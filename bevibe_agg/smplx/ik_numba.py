"""The closed-form SMPL-X IK of ik.py (KeypointIK.solve), compiled with numba: same algorithm, ~50x faster.

The per-person solver in ik.py does thousands of tiny numpy operations per person (2-3 ms); here the same code is a
compiled loop on 3-vectors and 3x3 matrices (~30-50 us per person, measured by bench/check_ik_batch.py), so SMPL-X for
tens of people fits in a fraction of a 33 ms step on one CPU core. Function by function it is a transcription of ik.py
(same names): keep the two in sync. `available` is False when numba is not installed; smplx_fit.py then falls back to
the numpy solvers.

Numerically it matches ik.py to ~1e-9 (bench/check_ik_batch.py), except in rare frames where a chain (spine,
neck+head) does not converge and its 20 iterations amplify rounding differences.
"""
import math
import os

import numpy as np

from .ik import ELBOW_AXIS, FRACTION_PI_MARGIN, KNEE_AXIS, NUM_JOINTS, KeypointIK
from .skeleton import J, KP, SMPLX_PARENTS

try:
    import numba
    available = True
except ImportError:  # pragma: no cover
    available = False

def _cache_dir():
    """A writable folder for numba's compiled code (the package folder may be read-only, e.g. in a container)."""
    import tempfile
    for d in (os.environ.get('NUMBA_CACHE_DIR'), os.path.join(os.path.expanduser('~'), '.cache', 'bevibe_numba'),
              os.path.join(tempfile.gettempdir(), 'bevibe_numba')):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                return d
        except OSError:
            pass
    return None


if available:
    _d = _cache_dir()
    if _d:
        os.environ['NUMBA_CACHE_DIR'] = _d
        numba.config.CACHE_DIR = _d
    njit = numba.njit(cache=_d is not None, fastmath=False, nogil=True)
else:  # keep the module importable
    def njit(f):
        return f

PAR = np.array(SMPLX_PARENTS, dtype=np.int64)
CHAIN_ITERS = KeypointIK.CHAIN_ITERS
COLLAR_MAX = KeypointIK.COLLAR_MAX
BEND_MIN_DEG = KeypointIK.BEND_MIN_DEG
KNEE = np.asarray(KNEE_AXIS, dtype=np.float64)
ELBOW_L = np.asarray(ELBOW_AXIS['left'], dtype=np.float64)
ELBOW_R = np.asarray(ELBOW_AXIS['right'], dtype=np.float64)
SPINE = np.array([J['spine1'], J['spine2'], J['spine3']], dtype=np.int64)
NECK_HEAD = np.array([J['neck'], J['head']], dtype=np.int64)

# keypoint and joint indices as plain ints (numba globals)
K_LHIP, K_RHIP, K_NECK = KP['left_hip'], KP['right_hip'], KP['neck']
K_LSHO, K_RSHO, K_LEYE, K_REYE = KP['left_shoulder'], KP['right_shoulder'], KP['left_eye'], KP['right_eye']
J_LHIP, J_RHIP, J_NECK, J_SPINE3 = J['left_hip'], J['right_hip'], J['neck'], J['spine3']
J_LSHO, J_RSHO, J_LEYE, J_REYE = J['left_shoulder'], J['right_shoulder'], J['left_eye_smplhf'], J['right_eye_smplhf']
# legs: hip, knee, ankle, foot joints; knee, ankle, big toe, small toe, heel keypoints
LEGS = np.array([[J['left_hip'], J['left_knee'], J['left_ankle'], J['left_foot']],
                 [J['right_hip'], J['right_knee'], J['right_ankle'], J['right_foot']]], dtype=np.int64)
LEGS_KP = np.array([[KP['left_knee'], KP['left_ankle'], KP['left_big_toe'], KP['left_small_toe'], KP['left_heel']],
                    [KP['right_knee'], KP['right_ankle'], KP['right_big_toe'], KP['right_small_toe'],
                     KP['right_heel']]], dtype=np.int64)
# arms: collar, shoulder, elbow, wrist joints; shoulder, elbow, wrist keypoints
ARMS = np.array([[J['left_collar'], J['left_shoulder'], J['left_elbow'], J['left_wrist']],
                 [J['right_collar'], J['right_shoulder'], J['right_elbow'], J['right_wrist']]], dtype=np.int64)
ARMS_KP = np.array([[KP['left_shoulder'], KP['left_elbow'], KP['left_wrist']],
                    [KP['right_shoulder'], KP['right_elbow'], KP['right_wrist']]], dtype=np.int64)


# ------------------------------------------------------------------------------------------------ 3D helpers
@njit
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit
def _mm(a, b):
    c = np.empty((3, 3))
    for i in range(3):
        for k in range(3):
            c[i, k] = a[i, 0] * b[0, k] + a[i, 1] * b[1, k] + a[i, 2] * b[2, k]
    return c


@njit
def _mtm(a, b):
    """a.T @ b"""
    c = np.empty((3, 3))
    for i in range(3):
        for k in range(3):
            c[i, k] = a[0, i] * b[0, k] + a[1, i] * b[1, k] + a[2, i] * b[2, k]
    return c


@njit
def _mmt(a, b):
    """a @ b.T"""
    c = np.empty((3, 3))
    for i in range(3):
        for k in range(3):
            c[i, k] = a[i, 0] * b[k, 0] + a[i, 1] * b[k, 1] + a[i, 2] * b[k, 2]
    return c


@njit
def _mv(a, v):
    return np.array([a[0, 0] * v[0] + a[0, 1] * v[1] + a[0, 2] * v[2],
                     a[1, 0] * v[0] + a[1, 1] * v[1] + a[1, 2] * v[2],
                     a[2, 0] * v[0] + a[2, 1] * v[1] + a[2, 2] * v[2]])


@njit
def _mtv(a, v):
    """a.T @ v"""
    return np.array([a[0, 0] * v[0] + a[1, 0] * v[1] + a[2, 0] * v[2],
                     a[0, 1] * v[0] + a[1, 1] * v[1] + a[2, 1] * v[2],
                     a[0, 2] * v[0] + a[1, 2] * v[1] + a[2, 2] * v[2]])


@njit
def _norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


@njit
def _unit(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n > 1e-9:
        return v / n, True
    return np.zeros(3), False


@njit
def _rotmat(axis, angle):
    x, y, z = axis[0], axis[1], axis[2]
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    r = np.empty((3, 3))
    r[0, 0], r[0, 1], r[0, 2] = t * x * x + c, t * x * y - s * z, t * x * z + s * y
    r[1, 0], r[1, 1], r[1, 2] = t * x * y + s * z, t * y * y + c, t * y * z - s * x
    r[2, 0], r[2, 1], r[2, 2] = t * x * z - s * y, t * y * z + s * x, t * z * z + c
    return r


@njit
def _angle(r):
    return math.acos(max(-1.0, min(1.0, (r[0, 0] + r[1, 1] + r[2, 2] - 1.0) / 2.0)))


@njit
def _frame_from(primary, secondary):
    a, ok = _unit(primary)
    if not ok:
        return np.eye(3), False
    b, ok = _unit(secondary - a * _dot(a, secondary))
    if not ok:
        return np.eye(3), False
    f = np.empty((3, 3))
    c = _cross(a, b)
    for i in range(3):
        f[i, 0], f[i, 1], f[i, 2] = a[i], b[i], c[i]
    return f, True


@njit
def _align(rest_p, target_p, rest_s, target_s, has_s):
    """ik.align; has_s = the secondary directions are given (not None)."""
    if has_s:
        fr, ok1 = _frame_from(rest_p, rest_s)
        ft, ok2 = _frame_from(target_p, target_s)
        if ok1 and ok2:
            return _mmt(ft, fr), True
    a, ok1 = _unit(rest_p)
    b, ok2 = _unit(target_p)
    if not (ok1 and ok2):
        return np.eye(3), False
    axis = _cross(a, b)
    s, c = math.sqrt(_dot(axis, axis)), _dot(a, b)
    if s < 1e-9:
        if c > 0:
            return np.eye(3), True
        if abs(a[0]) < 0.9:
            perp, _ = _unit(_cross(a, np.array([1.0, 0.0, 0.0])))
        else:
            perp, _ = _unit(_cross(a, np.array([0.0, 1.0, 0.0])))
        return _rotmat(perp, math.pi), True
    return _rotmat(axis / s, math.atan2(s, c)), True


@njit
def _rotvec_of(r):
    """Matrix -> rotation vector, as scipy (quaternion by the largest of trace/diagonal), for any angle."""
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    dec = np.array([r[0, 0], r[1, 1], r[2, 2], tr])
    ch = int(np.argmax(dec))
    q = np.empty(4)
    if ch != 3:
        i = ch
        j = (i + 1) % 3
        k = (j + 1) % 3
        q[i] = 1.0 - tr + 2.0 * r[i, i]
        q[j] = r[j, i] + r[i, j]
        q[k] = r[k, i] + r[i, k]
        q[3] = r[k, j] - r[j, k]
    else:
        q[0] = r[2, 1] - r[1, 2]
        q[1] = r[0, 2] - r[2, 0]
        q[2] = r[1, 0] - r[0, 1]
        q[3] = 1.0 + tr
    q = q / math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    if q[3] < 0:
        q = -q
    vn = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
    angle = 2.0 * math.atan2(vn, q[3])
    if angle <= 1e-3:
        a2 = angle * angle
        scale = 2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0
    else:
        scale = angle / math.sin(angle / 2.0)
    return np.array([scale * q[0], scale * q[1], scale * q[2]])


@njit
def _matrix_of(v):
    angle = _norm(v)
    if angle < 1e-12:
        return np.eye(3)
    return _rotmat(v / angle, angle)


@njit
def _fraction(r, f):
    angle = _angle(r)
    if angle < 1e-9:
        return np.eye(3)
    if angle > math.pi - FRACTION_PI_MARGIN:
        return _matrix_of(_rotvec_of(r) * f)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return _rotmat(axis / _norm(axis), angle * f)


# ------------------------------------------------------------------------------------------------ the solver
@njit
def _set_world(j, g, apply, local, world):
    pw = world[PAR[j]]
    if apply:
        local[j] = _mtm(pw, g)
    world[j] = _mm(pw, local[j])


@njit
def _fk(j, pelvis, rest, world):
    chain = np.empty(16, dtype=np.int64)
    n = 0
    while j > 0:
        chain[n] = j
        n += 1
        j = PAR[j]
    pos = pelvis.copy()
    for i in range(n - 1, -1, -1):
        c = chain[i]
        pos = pos + _mv(world[PAR[c]], rest[c] - rest[PAR[c]])
    return pos


@njit
def _solve_joint(j, rest_bone, target, t_ok, rest_hint, hint, h_ok, local, world):
    if not t_ok:
        _set_world(j, np.eye(3), False, local, world)
        return
    g = np.eye(3)
    ok = False
    if h_ok:
        g, ok = _align(rest_bone, target, rest_hint, hint, True)
    if not ok:
        g_cur = _mm(world[PAR[j]], local[j])
        swing, ok = _align(_mv(g_cur, rest_bone), target, rest_bone, rest_bone, False)
        if ok:
            g = _mm(swing, g_cur)
    _set_world(j, g, ok, local, world)


@njit
def _chain_end(g_base, p_base, base, chain, rels, rest):
    p, g, prev = p_base.copy(), g_base.copy(), base
    for i in range(len(chain)):
        j = chain[i]
        p = p + _mv(g, rest[j] - rest[prev])
        g = _mm(g, rels[i])
        prev = j
    return p, g


@njit
def _fit_chain(g_base, p_base, base, chain, rest, total, attached, mode, c0, prim, sec, has_s):
    """ik._fit_chain; the `directions` callback by mode: 0 = spine (attached neck, l/r shoulder: q0 - c0, q1 - q2),
    1 = neck+head (attached l/r eye: q0 - q1, (q0 + q1) / 2 - c0)."""
    n = len(chain)
    rel = _fraction(total, 1.0 / n)
    last = chain[-1]
    rels = np.empty((n, 3, 3))
    for _ in range(CHAIN_ITERS):
        for i in range(n):
            rels[i] = rel
        p, g = _chain_end(g_base, p_base, base, chain, rels, rest)
        q0 = p + _mv(g, attached[0] - rest[last])
        q1 = p + _mv(g, attached[1] - rest[last])
        if mode == 0:
            q2 = p + _mv(g, attached[2] - rest[last])
            fk_p, fk_s = q0 - c0, q1 - q2
        else:
            fk_p, fk_s = q0 - q1, 0.5 * (q0 + q1) - c0
        c, ok = _align(fk_p, prim, fk_s, sec, has_s)
        if not ok:
            break
        rel = _fraction(_mm(_mtm(g_base, c), g), 1.0 / n)
        if _angle(c) < 1e-4:
            break
    return rel


@njit
def _solve_hinge(top, mid, end, axis, upper, u_ok, lower, l_ok, rest, local, world):
    if not (u_ok and l_ok):
        return False
    uu, ok1 = _unit(upper)
    ll, ok2 = _unit(lower)
    if not (ok1 and ok2):
        return False
    if math.degrees(math.acos(max(-1.0, min(1.0, _dot(uu, ll))))) < BEND_MIN_DEG:
        return False
    u_rest = rest[mid] - rest[top]
    s_rest, _ = _unit(rest[end] - rest[mid])
    g0, _ = _align(u_rest, uu, u_rest, u_rest, False)
    a0 = _mv(g0, axis)
    a_par = uu * _dot(uu, a0)
    a_perp = a0 - a_par
    k_a, k_b = _dot(a_perp, ll), _dot(_cross(uu, a_perp), ll)
    rad = math.hypot(k_a, k_b)
    if rad < 1e-6:
        return False
    d = max(-1.0, min(1.0, (_dot(axis, s_rest) - _dot(a_par, ll)) / rad))
    base, spread = math.atan2(k_b, k_a), math.acos(d)
    parent_world = world[PAR[top]]
    best_g = np.eye(3)
    best_t = 0.0
    best_neg = True
    best_ang = 0.0
    for k in range(2):
        psi = base + spread if k == 0 else base - spread
        g = _mm(_rotmat(uu, psi), g0)
        target = _mtv(g, ll)
        v0 = s_rest - axis * _dot(axis, s_rest)
        v1 = target - axis * _dot(axis, target)
        theta = math.atan2(_dot(axis, _cross(v0, v1)), _dot(v0, v1))
        neg = theta <= 0
        ang = _angle(_mtm(local[top], _mtm(parent_world, g)))
        if k == 0 or (not neg and best_neg) or (neg == best_neg and ang < best_ang):
            best_g, best_t, best_neg, best_ang = g, theta, neg, ang
    local[top] = _mtm(world[PAR[top]], best_g)
    world[top] = best_g
    local[mid] = _rotmat(axis, best_t)
    world[mid] = _mm(best_g, local[mid])
    return True


@njit
def _limb(top, mid, end, axis, p_mid, v_mid, p_end, v_end, rest_hint, hint, h_ok, pelvis, rest, local, world):
    top_pos = _fk(top, pelvis, rest, world)
    upper = p_mid - top_pos
    lower = np.zeros(3)
    l_ok = False
    if v_end and v_mid:
        u, ok = _unit(upper)
        start = top_pos + u * _norm(rest[mid] - rest[top]) if ok else p_mid
        lower = p_end - start
        l_ok = True
    if not _solve_hinge(top, mid, end, axis, upper, v_mid, lower, l_ok, rest, local, world):
        _solve_joint(top, rest[mid] - rest[top], upper, v_mid, rest_hint, hint, h_ok, local, world)
        _solve_joint(mid, rest[end] - rest[mid], p_end - _fk(mid, pelvis, rest, world), v_end, rest_hint, hint,
                     False, local, world)


@njit
def _solve_one(kp, valid, rest, local, pelvis_out):
    """KeypointIK.solve for one person; `local` (55,3,3) holds the previous rotations and receives the new ones."""
    world = np.empty((NUM_JOINTS, 3, 3))
    for j in range(NUM_JOINTS):
        world[j] = np.eye(3)
    if not (valid[K_LHIP] and valid[K_RHIP]):
        return False
    lhip, rhip = kp[K_LHIP], kp[K_RHIP]
    hip_mid = 0.5 * (lhip + rhip)
    v_neck = True
    if valid[K_NECK]:
        neck = kp[K_NECK].copy()
    elif valid[K_LSHO] and valid[K_RSHO]:
        neck = 0.5 * (kp[K_LSHO] + kp[K_RSHO])
    else:
        neck = np.zeros(3)
        v_neck = False
    rest_hip_mid = 0.5 * (rest[J_LHIP] + rest[J_RHIP])
    rest_left = rest[J_LHIP] - rest[J_RHIP]
    rest_up = rest[J_NECK] - rest_hip_mid
    rest_fwd = _cross(rest_left, rest_up)

    # Pelvis
    up = neck - hip_mid
    g0, ok = _align(rest_left, lhip - rhip, rest_up, up, v_neck)
    if not ok:
        return False
    local[0] = g0
    world[0] = g0
    pelvis = hip_mid + _mv(g0, rest[0] - rest_hip_mid)

    # Spine
    v_sh = valid[K_LSHO] and valid[K_RSHO]
    sh_left = kp[K_LSHO] - kp[K_RSHO]
    trunk = False
    g_trunk = np.eye(3)
    if v_neck:
        g_trunk, trunk = _align(rest_up, up, rest[J_LSHO] - rest[J_RSHO], sh_left, v_sh)
    if trunk:
        att = np.empty((3, 3))
        att[0], att[1], att[2] = rest[J_NECK], rest[J_LSHO], rest[J_RSHO]
        rel = _fit_chain(world[0], pelvis, 0, SPINE, rest, _mtm(world[0], g_trunk), att, 0, hip_mid, up, sh_left,
                         v_sh)
        for j in SPINE:
            local[j] = rel
            world[j] = _mm(world[PAR[j]], local[j])
    else:
        for j in SPINE:
            _set_world(j, g_trunk, False, local, world)
    spine_rels = np.empty((3, 3, 3))
    for i in range(3):
        spine_rels[i] = local[SPINE[i]]
    spine3_pos = _chain_end(world[0], pelvis, 0, SPINE, spine_rels, rest)[0]

    # Legs
    for s in range(2):
        hip, knee, ankle, foot = LEGS[s, 0], LEGS[s, 1], LEGS[s, 2], LEGS[s, 3]
        kk, ka, kbt, kst, khe = LEGS_KP[s, 0], LEGS_KP[s, 1], LEGS_KP[s, 2], LEGS_KP[s, 3], LEGS_KP[s, 4]
        v_toe = valid[kbt] and valid[kst]
        toe = 0.5 * (kp[kbt] + kp[kst])
        h_ok = v_toe and valid[khe]
        hint = toe - kp[khe]
        _limb(hip, knee, ankle, KNEE, kp[kk], valid[kk], kp[ka], valid[ka], rest_fwd, hint, h_ok, pelvis, rest,
              local, world)
        _solve_joint(ankle, rest[foot] - rest[ankle], toe - _fk(ankle, pelvis, rest, world), v_toe, rest_fwd, hint,
                     False, local, world)
        _set_world(foot, g0, False, local, world)

    # Neck and head
    v_eyes = valid[K_LEYE] and valid[K_REYE]
    eyes_left = kp[K_LEYE] - kp[K_REYE]
    eyes_mid = 0.5 * (kp[K_LEYE] + kp[K_REYE])
    rest_eyes_mid = 0.5 * (rest[J_LEYE] + rest[J_REYE])
    g9 = world[J_SPINE3].copy()
    neck_pos = spine3_pos + _mv(g9, rest[J_NECK] - rest[J_SPINE3])
    head = False
    g_head = np.eye(3)
    if v_eyes and v_neck:
        g_head, head = _align(rest[J_LEYE] - rest[J_REYE], eyes_left, rest_eyes_mid - rest[J_NECK], eyes_mid - neck,
                              True)
    if head:
        att = np.empty((2, 3))
        att[0], att[1] = rest[J_LEYE], rest[J_REYE]
        rel = _fit_chain(g9, spine3_pos, J_SPINE3, NECK_HEAD, rest, _mtm(g9, g_head), att, 1, neck_pos, eyes_left,
                         eyes_mid - neck, True)
        for j in NECK_HEAD:
            local[j] = rel
            world[j] = _mm(world[PAR[j]], local[j])
    else:
        for j in NECK_HEAD:
            _set_world(j, g_head, False, local, world)

    # Arms
    for s in range(2):
        collar, sho, elb, wri = ARMS[s, 0], ARMS[s, 1], ARMS[s, 2], ARMS[s, 3]
        ks, ke, kw = ARMS_KP[s, 0], ARMS_KP[s, 1], ARMS_KP[s, 2]
        axis = ELBOW_L if s == 0 else ELBOW_R
        local[collar] = np.eye(3)
        world[collar] = world[PAR[collar]].copy()
        if valid[ks]:
            swing, ok = _align(_mv(world[collar], rest[sho] - rest[collar]),
                               kp[ks] - _fk(collar, pelvis, rest, world), rest[sho], rest[sho], False)
            if ok:
                ang = _angle(swing)
                if ang > COLLAR_MAX:
                    swing = _fraction(swing, COLLAR_MAX / ang)
                _set_world(collar, _mm(swing, world[collar]), True, local, world)
        _limb(sho, elb, wri, axis, kp[ke], valid[ke], kp[kw], valid[kw], rest_fwd, rest_fwd, False, pelvis, rest,
              local, world)
        _set_world(wri, g0, False, local, world)

    pelvis_out[:] = pelvis
    return True


@njit
def solve_many(kp, valid, rest, local, pelvis, ok):
    """kp (N,26,3), valid (N,26), rest (N,55,3), local (N,55,3,3) previous rotations (identity if none), in/out;
    pelvis (N,3) and ok (N,) out."""
    for i in range(kp.shape[0]):
        ok[i] = _solve_one(kp[i], valid[i], rest[i], local[i], pelvis[i])


@njit
def forward_many(local, rest, transl, pos):
    """SmplxSkeleton.forward for N people from local rotation matrices: pos (N,55,3) out."""
    world = np.empty((NUM_JOINTS, 3, 3))
    for n in range(local.shape[0]):
        for j in range(NUM_JOINTS):
            p = PAR[j]
            if p < 0:
                world[j] = local[n, j]
                pos[n, j] = rest[n, j] + transl[n]
            else:
                world[j] = _mm(world[p], local[n, j])
                pos[n, j] = pos[n, p] + _mv(world[p], rest[n, j] - rest[n, p])


@njit
def solve_rotvec_many(kp, valid, rest, prev, has_prev, rotvec, pelvis, ok, joints, do_joints):
    """solve_many with rotation vectors in and out (as ik.py: previous rotations `prev` (N,55,3) where has_prev,
    result rotvec (N,55,3)), plus the joint positions (N,55,3) by forward kinematics when do_joints."""
    local = np.empty((NUM_JOINTS, 3, 3))
    world = np.empty((NUM_JOINTS, 3, 3))
    for n in range(kp.shape[0]):
        for j in range(NUM_JOINTS):
            local[j] = _matrix_of(prev[n, j]) if has_prev[n] else np.eye(3)
        ok[n] = _solve_one(kp[n], valid[n], rest[n], local, pelvis[n])
        if not ok[n]:
            continue
        for j in range(NUM_JOINTS):
            rotvec[n, j] = _rotvec_of(local[j])
        if do_joints:
            transl = pelvis[n] - rest[n, 0]
            for j in range(NUM_JOINTS):
                p = PAR[j]
                if p < 0:
                    world[j] = local[j]
                    joints[n, j] = rest[n, j] + transl
                else:
                    world[j] = _mm(world[p], local[j])
                    joints[n, j] = joints[n, p] + _mv(world[p], rest[n, j] - rest[n, p])


def warmup():
    """Compiles the solver (or loads it from the cache) on synthetic data: no SMPL-X model needed, so it can run when
    a Docker image is built (`python -m bevibe_agg.smplx.ik_numba`)."""
    if not available:
        return False
    n = 1
    rest = np.zeros((n, NUM_JOINTS, 3))
    rest[0, :, 1] = np.linspace(-1, 1, NUM_JOINTS)
    kp = np.zeros((n, 26, 3))
    valid = np.zeros((n, 26), dtype=np.bool_)
    kp[0, K_LHIP], kp[0, K_RHIP] = (0.1, 0.0, 1.0), (-0.1, 0.0, 1.0)
    valid[0, K_LHIP] = valid[0, K_RHIP] = True
    solve_rotvec_many(kp, valid, rest, np.zeros((n, NUM_JOINTS, 3)), np.zeros(n, dtype=np.bool_),
                      np.zeros((n, NUM_JOINTS, 3)), np.zeros((n, 3)), np.zeros(n, dtype=np.bool_),
                      np.zeros((n, NUM_JOINTS, 3)), True)
    return True


if __name__ == '__main__':
    import time
    t0 = time.time()
    print('numba SMPL-X solver %s in %.1f s (cache: %s)' % (
        'ready' if warmup() else 'NOT available (numba missing)', time.time() - t0, os.environ.get('NUMBA_CACHE_DIR')))
