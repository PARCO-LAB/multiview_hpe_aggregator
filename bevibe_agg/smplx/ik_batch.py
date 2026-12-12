"""The closed-form SMPL-X IK of ik.py (KeypointIK.solve) for N people at once.

Same algorithm and same results as the per-person solver (tests/check in bench/check_ik_batch.py), but every step is a
numpy operation on all the people of a step, so the cost hardly grows with the number of people: the per-person solver
does ~2000 small numpy calls per person (2-3 ms), this one does them once per step.

Every "maybe missing" quantity of the per-person code (None there) is an array plus a validity mask here; where the
per-person code branches, both branches are computed and the masks pick, person by person, the one it would take.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .ik import ELBOW_AXIS, FRACTION_PI_MARGIN, KNEE_AXIS, NUM_JOINTS, KeypointIK
from .skeleton import J, KP

EYE = np.eye(3)
CHAIN_ITERS, COLLAR_MAX, BEND_MIN_DEG = KeypointIK.CHAIN_ITERS, KeypointIK.COLLAR_MAX, KeypointIK.BEND_MIN_DEG


# ---------------------------------------------------------------- vector helpers, batched over the first axis
def _dot(a, b):
    return np.einsum('ni,ni->n', a, b)


def _cross(a, b):
    """Same formula (and rounding) as ik._cross."""
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def _mv(m, v):
    """(N,3,3) @ (N,3) -> (N,3)."""
    return np.einsum('nij,nj->ni', m, v)


def _T(m):
    return np.swapaxes(m, -1, -2)


def _unit(v):
    n = np.sqrt(v[:, 0] * v[:, 0] + v[:, 1] * v[:, 1] + v[:, 2] * v[:, 2])
    ok = n > 1e-9
    with np.errstate(invalid='ignore', divide='ignore'):
        u = np.where(ok[:, None], v / np.where(ok, n, 1.0)[:, None], 0.0)
    return u, ok


def _rotmat(axis, angle):
    """Rodrigues, (N,3) unit axes and (N,) angles -> (N,3,3) (same formula as ik._rotmat)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    return np.stack([np.stack([t * x * x + c, t * x * y - s * z, t * x * z + s * y], axis=1),
                     np.stack([t * x * y + s * z, t * y * y + c, t * y * z - s * x], axis=1),
                     np.stack([t * x * z - s * y, t * y * z + s * x, t * z * z + c], axis=1)], axis=1)


def _angle(r):
    return np.arccos(np.clip((r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2] - 1.0) / 2.0, -1.0, 1.0))


def _frame_from(primary, secondary, s_ok):
    a, ok_a = _unit(primary)
    b = secondary - a * _dot(a, secondary)[:, None]
    b, ok_b = _unit(b)
    return np.stack([a, b, _cross(a, b)], axis=2), ok_a & s_ok & ok_b


def _swing(a, b):
    """Minimal rotation taking direction a to direction b (the fallback of ik.align); validity mask."""
    a, ok_a = _unit(a)
    b, ok_b = _unit(b)
    axis = _cross(a, b)
    s = np.sqrt(_dot(axis, axis))
    c = _dot(a, b)
    small = s < 1e-9
    with np.errstate(invalid='ignore', divide='ignore'):
        R = _rotmat(axis / np.where(small, 1.0, s)[:, None], np.arctan2(s, c))
    if small.any():
        # parallel (identity) or opposite (half turn about a perpendicular axis)
        use_x = np.abs(a[:, 0]) < 0.9
        ref = np.where(use_x[:, None], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        perp, _ = _unit(_cross(a, ref))
        half = _rotmat(perp, np.full(len(a), math.pi))
        R = np.where((small & (c > 0))[:, None, None], EYE, np.where(small[:, None, None], half, R))
    return R, ok_a & ok_b


def _align(rest_p, target_p, rest_s=None, target_s=None, s_ok=None):
    """ik.align: frame alignment where the secondary directions are given (s_ok) and not degenerate, otherwise the
    minimal rotation. Returns (N,3,3) and the validity mask (False where ik.align returns None)."""
    R, ok = _swing(rest_p, target_p)
    if rest_s is not None and s_ok is not None and s_ok.any():
        fr, ok_r = _frame_from(rest_p, rest_s, s_ok)
        ft, ok_t = _frame_from(target_p, target_s, s_ok)
        both = ok_r & ok_t
        R = np.where(both[:, None, None], ft @ _T(fr), R)
        ok = ok | both
    return R, ok


def _fraction(r, f):
    """ik._fraction: same axis, f times the angle (f scalar or (N,))."""
    n = len(r)
    f = np.broadcast_to(np.asarray(f, dtype=float), (n,))
    angle = _angle(r)
    out = np.broadcast_to(EYE, (n, 3, 3)).copy()
    normal = (angle >= 1e-9) & (angle <= math.pi - FRACTION_PI_MARGIN)
    if normal.any():
        rn, an = r[normal], angle[normal]
        axis = np.stack([rn[:, 2, 1] - rn[:, 1, 2], rn[:, 0, 2] - rn[:, 2, 0], rn[:, 1, 0] - rn[:, 0, 1]], axis=1)
        out[normal] = _rotmat(axis / np.linalg.norm(axis, axis=1)[:, None], an * f[normal])
    near_pi = angle > math.pi - FRACTION_PI_MARGIN
    if near_pi.any():
        out[near_pi] = Rotation.from_rotvec(Rotation.from_matrix(r[near_pi]).as_rotvec()
                                            * f[near_pi][:, None]).as_matrix()
    return out


class BatchKeypointIK:
    """KeypointIK.solve for N people: kp (N,26,3), valid (N,26), betas (N,B), prev_local (N,55,3) with has_prev (N,)."""

    def __init__(self, skeleton):
        self.sk = skeleton
        self.parents = list(skeleton.parents)

    def rest_joints(self, betas):
        b = np.zeros((len(betas), self.sk.num_betas))
        b[:, :min(betas.shape[1], self.sk.num_betas)] = betas[:, :self.sk.num_betas]
        return self.sk.j_template[None] + np.einsum('jck,nk->njc', self.sk.j_dirs, b)

    def forward(self, rotvec, betas, transl):
        """SmplxSkeleton.forward for N people: (N,55,3) local rotvecs -> (N,55,3) joint positions."""
        n = len(rotvec)
        rest = self.rest_joints(betas)
        local = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(n, NUM_JOINTS, 3, 3)
        world = np.empty_like(local)
        pos = np.empty((n, NUM_JOINTS, 3))
        for j, p in enumerate(self.parents):
            if p < 0:
                world[:, j] = local[:, j]
                pos[:, j] = rest[:, j]
            else:
                world[:, j] = world[:, p] @ local[:, j]
                pos[:, j] = pos[:, p] + _mv(world[:, p], rest[:, j] - rest[:, p])
        return pos + transl[:, None]

    def solve(self, kp, valid, betas, prev_local=None, has_prev=None):
        """Returns (rotvec (N,55,3), pelvis (N,3), ok (N,)); ok is False where KeypointIK.solve returns None."""
        N = len(kp)
        par = self.parents
        rest = self.rest_joints(betas)
        local = np.broadcast_to(EYE, (N, NUM_JOINTS, 3, 3)).copy()
        if prev_local is not None:
            hp = np.ones(N, bool) if has_prev is None else has_prev
            if hp.any():
                local[hp] = Rotation.from_rotvec(prev_local[hp].reshape(-1, 3)).as_matrix().reshape(-1, NUM_JOINTS,
                                                                                                  3, 3)
        world = np.broadcast_to(EYE, (N, NUM_JOINTS, 3, 3)).copy()
        kp = np.where(valid[..., None], kp, 0.0)

        def p(name):
            return kp[:, KP[name]], valid[:, KP[name]]

        def mid(a, b):
            (pa, va), (pb, vb) = p(a), p(b)
            return 0.5 * (pa + pb), va & vb

        def r(name):
            return rest[:, J[name]]

        def set_world(j, g, apply, active):
            """ik set_world on the `active` people: the new world rotation g where `apply`, else keep local."""
            pw = world[:, par[j]]
            if g is not None:
                m = apply & active
                local[m, j] = _T(pw[m]) @ g[m]
            world[active, j] = pw[active] @ local[active, j]

        def solve_joint(j, rest_bone, target, t_ok, active, rest_hint=None, hint=None, h_ok=None):
            """ik solve_joint on the `active` people."""
            if rest_bone.ndim == 1:
                rest_bone = np.broadcast_to(rest_bone, (N, 3))
            g_cur = world[:, par[j]] @ local[:, j]
            swing, ok_s = _swing(_mv(g_cur, rest_bone), target)
            g, ok = swing @ g_cur, ok_s
            if hint is not None and h_ok is not None and h_ok.any():
                gh, ok_h = _align(rest_bone, target, rest_hint, hint, h_ok)
                use = h_ok & ok_h
                g = np.where(use[:, None, None], gh, g)
                ok = np.where(use, True, ok)
            set_world(j, g, t_ok & ok, active)

        lhip, _ = p('left_hip')
        rhip, _ = p('right_hip')
        ok_all = valid[:, KP['left_hip']] & valid[:, KP['right_hip']]
        hip_mid = 0.5 * (lhip + rhip)
        pn, vn = p('neck')
        ms, vms = mid('left_shoulder', 'right_shoulder')
        neck, v_neck = np.where(vn[:, None], pn, ms), vn | vms
        rest_hip_mid = 0.5 * (r('left_hip') + r('right_hip'))
        rest_left = r('left_hip') - r('right_hip')
        rest_up = r('neck') - rest_hip_mid
        rest_fwd = _cross(rest_left, rest_up)

        # Pelvis
        up, v_up = neck - hip_mid, v_neck
        g0, ok0 = _align(rest_left, lhip - rhip, rest_up, up, v_up)
        ok_all &= ok0
        local[:, 0] = g0
        world[:, 0] = g0
        pelvis = hip_mid + _mv(g0, rest[:, 0] - rest_hip_mid)
        alive = ok_all

        def chain_end(g_base, p_base, base, chain, rel_list):
            pp, g, prev = p_base, g_base, base
            for j, loc in zip(chain, rel_list):
                pp = pp + _mv(g, rest[:, j] - rest[:, prev])
                g = g @ loc
                prev = j
            return pp, g

        def fit_chain(g_base, p_base, base, chain, total, attached, directions, active):
            n = len(chain)
            rel = _fraction(total, 1.0 / n)
            last = chain[-1]
            act = active.copy()
            for _ in range(CHAIN_ITERS):
                if not act.any():
                    break
                pp, g = chain_end(g_base, p_base, base, chain, [rel] * n)
                q = [pp + _mv(g, x - rest[:, last]) for x in attached]
                fk_p, fk_s, prim, sec, s_ok = directions(q)
                c, ok_c = _align(fk_p, prim, fk_s, sec, s_ok)
                upd = act & ok_c
                new = _fraction(_T(g_base) @ c @ g, 1.0 / n)
                rel = np.where(upd[:, None, None], new, rel)
                act = upd & (_angle(c) >= 1e-4)
            return rel

        # Spine
        ls, vls = p('left_shoulder')
        rs, vrs = p('right_shoulder')
        sh_left, v_sh = ls - rs, vls & vrs
        spine = [J['spine1'], J['spine2'], J['spine3']]
        g_trunk, ok_t = _align(rest_up, up, r('left_shoulder') - r('right_shoulder'), sh_left, v_sh)
        trunk = alive & v_up & ok_t
        if trunk.any():
            rel = fit_chain(world[:, 0], pelvis, 0, spine, _T(world[:, 0]) @ g_trunk,
                            [r('neck'), r('left_shoulder'), r('right_shoulder')],
                            lambda q: (q[0] - hip_mid, q[1] - q[2], up, sh_left, v_sh), trunk)
            for j in spine:
                local[trunk, j] = rel[trunk]
                world[trunk, j] = world[trunk, par[j]] @ local[trunk, j]
        for j in spine:
            set_world(j, None, None, alive & ~trunk)
        spine3_pos = chain_end(world[:, 0], pelvis, 0, spine, [local[:, j] for j in spine])[0]

        def fk(j):
            chain = []
            while j > 0:
                chain.append(j)
                j = par[j]
            pos = pelvis
            for c in reversed(chain):
                pos = pos + _mv(world[:, par[c]], rest[:, c] - rest[:, par[c]])
            return pos

        def solve_hinge(top, mid_j, end, axis, upper, lower, ok_in, active):
            """ik._solve_hinge on the `active` people; returns the people where it applied."""
            uu, ok_u = _unit(upper)
            ll, ok_l = _unit(lower)
            ok = active & ok_in & ok_u & ok_l
            bend = np.degrees(np.arccos(np.clip(_dot(uu, ll), -1, 1)))
            ok &= ~(bend < BEND_MIN_DEG)
            if not ok.any():
                return ok
            u_rest = rest[:, mid_j] - rest[:, top]
            s_rest, _ = _unit(rest[:, end] - rest[:, mid_j])
            g0h, _ = _swing(u_rest, uu)
            a0 = g0h @ axis
            a_par = uu * _dot(uu, a0)[:, None]
            a_perp = a0 - a_par
            k_a, k_b = _dot(a_perp, ll), _dot(_cross(uu, a_perp), ll)
            rad = np.hypot(k_a, k_b)
            ok &= ~(rad < 1e-6)
            if not ok.any():
                return ok
            with np.errstate(invalid='ignore', divide='ignore'):
                d = np.clip((s_rest @ axis - _dot(a_par, ll)) / np.where(rad > 0, rad, 1.0), -1.0, 1.0)
            base, spread = np.arctan2(k_b, k_a), np.arccos(d)
            parent_world = world[:, par[top]]
            v0 = s_rest - axis[None] * (s_rest @ axis)[:, None]
            best = None
            for psi in (base + spread, base - spread):
                g = _rotmat(uu, psi) @ g0h
                target = _mv(_T(g), ll)
                v1 = target - axis[None] * (target @ axis)[:, None]
                theta = np.arctan2(_cross(v0, v1) @ axis, _dot(v0, v1))
                key = (theta <= 0, _angle(_T(local[:, top]) @ (_T(parent_world) @ g)))
                if best is None:
                    best = (key, g, theta)
                else:
                    (b0, b1), bg, bt = best
                    better = (key[0] < b0) | ((key[0] == b0) & (key[1] < b1))
                    best = ((np.where(better, key[0], b0), np.where(better, key[1], b1)),
                            np.where(better[:, None, None], g, bg), np.where(better, theta, bt))
            _, g, theta = best
            local[ok, top] = _T(parent_world[ok]) @ g[ok]
            world[ok, top] = g[ok]
            lm = _rotmat(np.broadcast_to(axis, (N, 3)), theta)
            local[ok, mid_j] = lm[ok]
            world[ok, mid_j] = g[ok] @ lm[ok]
            return ok

        def limb(top, mid_j, end, axis, p_mid, v_mid, p_end, v_end, active, rest_hint=None, hint=None, h_ok=None):
            top_pos = fk(top)
            upper = p_mid - top_pos
            u, ok_u = _unit(upper)
            start = np.where((v_mid & ok_u)[:, None], top_pos + u * np.linalg.norm(rest[:, mid_j] - rest[:, top],
                                                                                    axis=1)[:, None], p_mid)
            lower, v_lower = p_end - start, v_end & v_mid
            done = solve_hinge(top, mid_j, end, axis, upper, lower, v_mid & v_lower, active)
            rest_act = active & ~done
            if rest_act.any():
                solve_joint(top, rest[:, mid_j] - rest[:, top], upper, v_mid, rest_act, rest_hint, hint, h_ok)
                solve_joint(mid_j, rest[:, end] - rest[:, mid_j], p_end - fk(mid_j), v_end, rest_act)

        # Legs
        for s in ('left', 'right'):
            hip, knee, ankle = J[s + '_hip'], J[s + '_knee'], J[s + '_ankle']
            pa, va = p(s + '_ankle')
            toe, v_toe = mid(s + '_big_toe', s + '_small_toe')
            heel, v_heel = p(s + '_heel')
            h_ok = v_toe & v_heel
            pk, vk = p(s + '_knee')
            limb(hip, knee, ankle, KNEE_AXIS, pk, vk, pa, va, alive, rest_fwd, toe - heel, h_ok)
            foot = J[s + '_foot']
            solve_joint(ankle, rest[:, foot] - rest[:, ankle], toe - fk(ankle), v_toe, alive)
            set_world(foot, None, None, alive)

        # Neck and head
        le, vle = p('left_eye')
        re_, vre = p('right_eye')
        eyes_left, v_eyes = le - re_, vle & vre
        eyes_mid = 0.5 * (le + re_)
        rest_eyes_mid = 0.5 * (r('left_eye_smplhf') + r('right_eye_smplhf'))
        g9 = world[:, J['spine3']]
        neck_pos = spine3_pos + _mv(g9, r('neck') - r('spine3'))
        head_ok = alive & v_eyes & v_neck
        g_head, ok_h = _align(r('left_eye_smplhf') - r('right_eye_smplhf'), eyes_left, rest_eyes_mid - r('neck'),
                              eyes_mid - neck, head_ok)
        head_ok &= ok_h
        if head_ok.any():
            rel = fit_chain(g9, spine3_pos, J['spine3'], [J['neck'], J['head']], _T(g9) @ g_head,
                            [r('left_eye_smplhf'), r('right_eye_smplhf')],
                            lambda q: (q[0] - q[1], 0.5 * (q[0] + q[1]) - neck_pos, eyes_left, eyes_mid - neck,
                                       np.ones(N, bool)), head_ok)
            for j in (J['neck'], J['head']):
                local[head_ok, j] = rel[head_ok]
                world[head_ok, j] = world[head_ok, par[j]] @ local[head_ok, j]
        for j in (J['neck'], J['head']):
            set_world(j, None, None, alive & ~head_ok)

        # Arms
        for s in ('left', 'right'):
            collar, sho, elb, wri = J[s + '_collar'], J[s + '_shoulder'], J[s + '_elbow'], J[s + '_wrist']
            local[alive, collar] = EYE
            world[alive, collar] = world[alive, par[collar]]
            p_sho, v_sho = p(s + '_shoulder')
            if (alive & v_sho).any():
                swing, ok_s = _swing(_mv(world[:, collar], rest[:, sho] - rest[:, collar]), p_sho - fk(collar))
                m = alive & v_sho & ok_s
                ang = _angle(swing)
                big = m & (ang > COLLAR_MAX)
                if big.any():
                    swing[big] = _fraction(swing[big], COLLAR_MAX / ang[big])
                set_world(collar, swing @ world[:, collar], m, alive)
            pe, ve = p(s + '_elbow')
            pw_, vw = p(s + '_wrist')
            limb(sho, elb, wri, ELBOW_AXIS[s], pe, ve, pw_, vw, alive)
            set_world(wri, None, None, alive)

        rotvec = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(N, NUM_JOINTS, 3)
        return rotvec, pelvis, ok_all
