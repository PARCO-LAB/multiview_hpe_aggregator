"""Numba solver of the skeleton fit: one person, one step (fit.py prepares the inputs and keeps the state).

Unknowns: the local rotations of the body joints (model.py) and the pelvis position. Each SQP iteration linearizes
around the current pose and solves the QP

    min  1/2 sum_k (p_k + J_k D - xbar_k)' I_k (p_k + J_k D - xbar_k)  +  1/2 sum_i lambda_i (a_i + D_i - apred_i)^2
         + w/2 (|q + M D - mu_c|_P_c - tau)_+^2
    s.t. lo <= D <= hi                       (trust region, coordinate ranges, max velocity and acceleration: hard)
         G D >= h                            (ball-joint limits, self-collision: linearized; exact L1 penalty, so
                                              they hold whenever the boxes allow it)

- p_k, J_k: model keypoint k and its Jacobian (forward kinematics);
- I_k, xbar_k: the views of keypoint k combined with their information matrices (RGB-D ray model: precise across the
  camera ray, imprecise along it), each view reweighted (Cauchy) by its distance from the model at the start of the
  iteration: views the body cannot explain (occluded keypoint with the depth of the occluder) drop out;
- a: displacement of each degree of freedom since the previous step (rotation vector in the parent frame, AXES
  coordinate, pelvis translation), apred = constant-velocity prediction; lambda: weak prior that holds unobserved joints;
- q, M: pose coordinates (root excluded) and their derivative; mu_c, P_c: mean and precision of the most likely
  component of the pose mixture learned from AMASS (prior.py), w its weight (0: no prior), tau the
  Mahalanobis radius inside which it does not act (0: plain Gaussian);
- rows of G: n . d >= c on the bone direction d of a ball joint, twist range, and dist(capsule_a, capsule_b) >=
  coll_scale * (r_a + r_b) for the pairs closer than that plus a margin.

The QP is solved by a primal-dual interior point method (qp_solve), about 10 factorizations of a 38 x 38 matrix.
"""
import math

import numpy as np
from numba import njit

FIXED, BALL, AXES, ROOT = 0, 1, 2, 3
NJ = 22
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19], dtype=np.int64)
RHO_LIMIT = 1e3   # L1 penalty of the rows (qp_solve, scaled units): above their multipliers, so they hold exactly
RHO_COLL = 1e3
LIMIT_MARGIN = 0.3    # direction rows enter the QP when within this (cosine units) of their limit
TWIST_MARGIN = 0.4    # rad


@njit(cache=True)
def rot_exp(v):
    th = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    R = np.eye(3)
    if th < 1e-12:
        R[0, 1], R[0, 2], R[1, 0], R[1, 2], R[2, 0], R[2, 1] = -v[2], v[1], v[2], -v[0], -v[1], v[0]
        return R
    x, y, z = v[0] / th, v[1] / th, v[2] / th
    c, s = math.cos(th), math.sin(th)
    t = 1.0 - c
    R[0, 0], R[0, 1], R[0, 2] = t * x * x + c, t * x * y - s * z, t * x * z + s * y
    R[1, 0], R[1, 1], R[1, 2] = t * x * y + s * z, t * y * y + c, t * y * z - s * x
    R[2, 0], R[2, 1], R[2, 2] = t * x * z - s * y, t * y * z + s * x, t * z * z + c
    return R


@njit(cache=True)
def rot_log(R):
    """Rotation vector of R (robust near pi, through the quaternion)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    # quaternion (w, x, y, z), Shepperd
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    if w < 0.0:
        w, x, y, z = -w, -x, -y, -z
    n = math.sqrt(x * x + y * y + z * z)
    out = np.zeros(3)
    if n < 1e-12:
        out[0], out[1], out[2] = 2.0 * x, 2.0 * y, 2.0 * z
        return out
    ang = 2.0 * math.atan2(n, w)
    out[0], out[1], out[2] = x / n * ang, y / n * ang, z / n * ang
    return out


@njit(cache=True)
def twist_angle(R, b):
    """Rotation of R about the unit axis b (swing-twist decomposition), in (-pi, pi]."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    w = math.sqrt(max(tr + 1.0, 0.0)) / 2.0
    # vector part from the antisymmetric part (valid when w is not ~0); otherwise via rot_log
    if w > 1e-3:
        x, y, z = (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)
    else:
        v = rot_log(R)
        ang = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        s = math.sin(ang / 2) / max(ang, 1e-12)
        w = math.cos(ang / 2)
        x, y, z = v[0] * s, v[1] * s, v[2] * s
    p = x * b[0] + y * b[1] + z * b[2]
    t = 2.0 * math.atan2(p, w)
    if t > math.pi:
        t -= 2 * math.pi
    elif t <= -math.pi:
        t += 2 * math.pi
    return t


@njit(cache=True)
def hinge_rot(axis, th):
    v = np.empty(3)
    v[0], v[1], v[2] = axis[0] * th, axis[1] * th, axis[2] * th
    return rot_exp(v)


@njit(cache=True)
def axes_rot(axes, n, th):
    """Rotation of an AXES joint: Rot(a1, q1) Rot(a2, q2) ... (n axes, rows of axes; coordinates th)."""
    R = np.eye(3)
    for i in range(n):
        R = R @ hinge_rot(axes[i], th[i])
    return R


@njit(cache=True)
def forward(R, t, rest, W, o):
    """World rotations W (22,3,3) and positions o (22,3) of the joints; R[0] is the pelvis world rotation."""
    W[0] = R[0]
    o[0] = t
    for j in range(1, NJ):
        p = PARENTS[j]
        W[j] = W[p] @ R[j]
        o[j] = o[p] + W[p] @ (rest[j] - rest[p])


@njit(cache=True)
def point_jacobian(f, pt, W, o, kind, dof, nax, axes, theta, Jout):
    """Jacobian (3, ND) of a point rigidly attached to joint frame f, at world position pt; Jout is zeroed here."""
    Jout[:] = 0.0
    a = f
    while a >= 0:
        k = kind[a]
        if k == ROOT:
            d = dof[a]
            r0, r1, r2 = pt[0] - o[a, 0], pt[1] - o[a, 1], pt[2] - o[a, 2]
            # e_x x r = (0, -r2, r1), e_y x r = (r2, 0, -r0), e_z x r = (-r1, r0, 0)
            Jout[1, d] -= r2
            Jout[2, d] += r1
            Jout[0, d + 1] += r2
            Jout[2, d + 1] -= r0
            Jout[0, d + 2] -= r1
            Jout[1, d + 2] += r0
            Jout[0, d + 3] += 1.0
            Jout[1, d + 4] += 1.0
            Jout[2, d + 5] += 1.0
        elif k == BALL:
            p = PARENTS[a]
            r0, r1, r2 = pt[0] - o[a, 0], pt[1] - o[a, 1], pt[2] - o[a, 2]
            d = dof[a]
            for i in range(3):
                w0, w1, w2 = W[p, 0, i], W[p, 1, i], W[p, 2, i]
                Jout[0, d + i] += w1 * r2 - w2 * r1
                Jout[1, d + i] += w2 * r0 - w0 * r2
                Jout[2, d + i] += w0 * r1 - w1 * r0
        elif k == AXES:
            # coordinate i turns about axis i carried by the rotations of the coordinates before it
            p = PARENTS[a]
            r0, r1, r2 = pt[0] - o[a, 0], pt[1] - o[a, 1], pt[2] - o[a, 2]
            d = dof[a]
            M = W[p].copy()
            for i in range(nax[a]):
                w = M @ axes[a, i]
                Jout[0, d + i] += w[1] * r2 - w[2] * r1
                Jout[1, d + i] += w[2] * r0 - w[0] * r2
                Jout[2, d + i] += w[0] * r1 - w[1] * r0
                M = M @ hinge_rot(axes[a, i], theta[a, i])
        a = PARENTS[a]


@njit(cache=True)
def displacement(R, t, theta, Rprev, tprev, thprev, kind, dof, nax, a):
    """Displacement a (ND) of each degree of freedom from the previous pose."""
    for j in range(NJ):
        k = kind[j]
        d = dof[j]
        if k == ROOT:
            v = rot_log(R[0] @ Rprev[0].T)
            for i in range(3):
                a[d + i] = v[i]
                a[d + 3 + i] = t[i] - tprev[i]
        elif k == BALL:
            v = rot_log(R[j] @ Rprev[j].T)
            for i in range(3):
                a[d + i] = v[i]
        elif k == AXES:
            for i in range(nax[j]):
                a[d + i] = theta[j, i] - thprev[j, i]


@njit(cache=True)
def apply_step(D, R, t, theta, kind, dof, nax, axes):
    for j in range(NJ):
        k = kind[j]
        d = dof[j]
        if k == ROOT:
            R[0] = rot_exp(D[d:d + 3]) @ R[0]
            for i in range(3):
                t[i] += D[d + 3 + i]
        elif k == BALL:
            R[j] = rot_exp(D[d:d + 3]) @ R[j]
        elif k == AXES:
            for i in range(nax[j]):
                theta[j, i] += D[d + i]
            R[j] = axes_rot(axes[j], nax[j], theta[j])


@njit(cache=True)
def closest_segments(p1, q1, p2, q2):
    """Closest points of segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection 5.1.9): (s, t)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1 @ d1
    e = d2 @ d2
    f = d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return 0.0, 0.0
    if a <= eps:
        return 0.0, min(max(f / e, 0.0), 1.0)
    c = d1 @ r
    if e <= eps:
        return min(max(-c / a, 0.0), 1.0), 0.0
    b = d1 @ d2
    den = a * e - b * b
    s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > eps else 0.0
    tt = (b * s + f) / e
    if tt < 0.0:
        tt = 0.0
        s = min(max(-c / a, 0.0), 1.0)
    elif tt > 1.0:
        tt = 1.0
        s = min(max((b - c) / a, 0.0), 1.0)
    return s, tt


@njit(cache=True)
def _chol_solve(K, b, L, y, x):
    """Solves K x = b (K symmetric positive definite) by Cholesky, into the preallocated L, y, x."""
    n = len(b)
    for i in range(n):
        for j in range(i + 1):
            s = K[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                L[i, i] = math.sqrt(max(s, 1e-14))
            else:
                L[i, j] = s / L[j, j]
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= L[i, k] * y[k]
        y[i] = s / L[i, i]
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= L[k, i] * x[k]
        x[i] = s / L[i, i]


@njit(cache=True)
def _max_step(s, ds):
    a = 1.0
    for i in range(len(s)):
        if ds[i] < 0.0:
            a = min(a, -s[i] / ds[i])
    return a


@njit(cache=True)
def qp_solve(H, g, lo, hi, G, h, rho, nrows, x):
    """min 1/2 x'Hx + g'x + sum_i rho_i e_i  s.t. lo <= x <= hi,  G_i x + e_i >= h_i,  e_i >= 0.

    The rows G x >= h hold exactly whenever they can (exact L1 penalty, rho above their multipliers); the e_i keep
    the problem feasible when they cannot (e.g. the box of the velocity limits does not reach them). Primal-dual
    interior point with Mehrotra's predictor-corrector; the e_i are eliminated, so each iteration factorizes one
    n x n matrix. The problem is scaled first (objective by its largest curvature, rows to unit norm; rows without
    first-order effect are left out), so rho is in those units. x: result. Returns the number of iterations (0: the
    unconstrained minimum was feasible)."""
    n = len(g)
    eps = 1e-8
    sc = 1e-12
    for i in range(n):
        sc = max(sc, H[i, i])
    H = H / sc
    g = g / sc
    G0, h0, rho0 = G, h, rho
    G = np.empty((max(nrows, 1), n))
    h = np.empty(max(nrows, 1))
    rho = np.empty(max(nrows, 1))
    m = 0
    for r in range(nrows):
        nr_ = math.sqrt(G0[r] @ G0[r])
        if nr_ > 1e-9:
            G[m] = G0[r] / nr_
            h[m] = h0[r] / nr_
            rho[m] = rho0[r]
            m += 1
    G = G[:m]
    h = h[:m]
    rho = rho[:m]
    K = np.empty((n, n))
    L = np.empty((n, n))
    yv = np.empty(n)
    # common case: the unconstrained minimum already satisfies the box and the rows -> it is the solution
    _chol_solve(H, -g, L, yv, x)
    inside = True
    for i in range(n):
        if not (lo[i] <= x[i] <= hi[i]):
            inside = False
            break
    if inside:
        for r in range(m):
            if G[r] @ x < h[r]:
                inside = False
                break
    if inside:
        return 0
    # starting point: x in the middle of the box, e making the rows feasible
    for i in range(n):
        if hi[i] - lo[i] < 1e-9:
            hi[i] = lo[i] + 1e-9
        x[i] = 0.5 * (lo[i] + hi[i]) if not (lo[i] < 0.0 < hi[i]) else 0.0
        x[i] = min(max(x[i], lo[i] + 0.1 * (hi[i] - lo[i])), hi[i] - 0.1 * (hi[i] - lo[i]))
    e = np.empty(m)
    for r in range(m):
        e[r] = max(h[r] - G[r] @ x, 0.0) + 0.1
    s_lo = x - lo
    s_hi = hi - x
    s_r = np.empty(m)
    for r in range(m):
        s_r[r] = G[r] @ x + e[r] - h[r]
    s_e = e.copy()
    z_lo = np.ones(n)
    z_hi = np.ones(n)
    z_r = np.ones(m)
    z_e = np.maximum(rho - 1.0, 1.0)   # e = 0 at the optimum of a satisfied row: its multiplier is rho
    N = 2 * n + 2 * m
    dx = np.empty(n)
    bx = np.empty(n)
    Gdx = np.empty(m)
    it = 0
    for it in range(60):
        # residuals: stationarity (x, e) and primal (A y - b - s)
        r_dx = H @ x + g - z_lo + z_hi
        for r in range(m):
            r_dx -= z_r[r] * G[r]
        r_de = rho + eps * e - z_r - z_e
        r_lo = x - lo - s_lo
        r_hi = hi - x - s_hi
        r_r = np.empty(m)
        for r in range(m):
            r_r[r] = G[r] @ x + e[r] - h[r] - s_r[r]
        r_e = e - s_e
        mu = (s_lo @ z_lo + s_hi @ z_hi + s_r @ z_r + s_e @ z_e) / N
        res = max(np.max(np.abs(r_dx)), np.max(np.abs(r_lo)), np.max(np.abs(r_hi)))
        if m > 0:
            res = max(res, np.max(np.abs(r_de)), np.max(np.abs(r_r)), np.max(np.abs(r_e)))
        if mu < 1e-10 and res < 1e-8:
            break
        d_lo = z_lo / s_lo
        d_hi = z_hi / s_hi
        d_r = z_r / s_r
        d_e = z_e / s_e
        den = eps + d_r + d_e
        w_r = d_r * (eps + d_e) / den
        # matrix of the reduced system (the same for predictor and corrector)
        K[:, :] = H
        for i in range(n):
            K[i, i] += d_lo[i] + d_hi[i]
        for r in range(m):
            for a in range(n):
                ga = G[r, a]
                if ga != 0.0:
                    for b in range(n):
                        K[a, b] += w_r[r] * ga * G[r, b]
        # two solves: predictor (sigma = 0), corrector (Mehrotra)
        t_lo = -s_lo * z_lo
        t_hi = -s_hi * z_hi
        t_r = -s_r * z_r
        t_e = -s_e * z_e
        for phase in range(2):
            b_e = -r_de + (t_r / s_r - d_r * r_r) + (t_e / s_e - d_e * r_e)
            bx[:] = -r_dx + (t_lo / s_lo - d_lo * r_lo) - (t_hi / s_hi - d_hi * r_hi)
            for r in range(m):
                bx += (t_r[r] / s_r[r] - d_r[r] * r_r[r] - d_r[r] * b_e[r] / den[r]) * G[r]
            _chol_solve(K, bx, L, yv, dx)
            for r in range(m):
                Gdx[r] = G[r] @ dx
            de = (b_e - d_r * Gdx) / den
            ds_lo = dx + r_lo
            ds_hi = -dx + r_hi
            ds_r = Gdx + de + r_r
            ds_e = de + r_e
            dz_lo = (t_lo - z_lo * ds_lo) / s_lo
            dz_hi = (t_hi - z_hi * ds_hi) / s_hi
            dz_r = (t_r - z_r * ds_r) / s_r
            dz_e = (t_e - z_e * ds_e) / s_e
            a_p = min(_max_step(s_lo, ds_lo), _max_step(s_hi, ds_hi), _max_step(s_r, ds_r), _max_step(s_e, ds_e))
            a_d = min(_max_step(z_lo, dz_lo), _max_step(z_hi, dz_hi), _max_step(z_r, dz_r), _max_step(z_e, dz_e))
            if phase == 0:
                a = min(a_p, a_d)
                mu_aff = ((s_lo + a * ds_lo) @ (z_lo + a * dz_lo) + (s_hi + a * ds_hi) @ (z_hi + a * dz_hi)
                          + (s_r + a * ds_r) @ (z_r + a * dz_r) + (s_e + a * ds_e) @ (z_e + a * dz_e)) / N
                sigma = (mu_aff / mu) ** 3
                t_lo = sigma * mu - s_lo * z_lo - ds_lo * dz_lo
                t_hi = sigma * mu - s_hi * z_hi - ds_hi * dz_hi
                t_r = sigma * mu - s_r * z_r - ds_r * dz_r
                t_e = sigma * mu - s_e * z_e - ds_e * dz_e
        a = min(1.0, 0.99 * min(a_p, a_d))
        x += a * dx
        e += a * de
        s_lo += a * ds_lo
        s_hi += a * ds_hi
        s_r += a * ds_r
        s_e += a * ds_e
        z_lo += a * dz_lo
        z_hi += a * dz_hi
        z_r += a * dz_r
        z_e += a * dz_e
    for i in range(n):
        x[i] = min(max(x[i], lo[i]), hi[i])
    return it + 1


@njit(cache=True)
def left_jacobian_inv(v, out):
    """Inverse left Jacobian of SO(3) at v: exp(D) exp(v) = exp(v + J_l^-1(v) D) to first order."""
    th = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    K = np.zeros((3, 3))
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -v[2], v[1], v[2], -v[0], -v[1], v[0]
    if th < 1e-6:
        c = 1.0 / 12.0
    else:
        c = 1.0 / (th * th) - (1.0 + math.cos(th)) / (2.0 * th * math.sin(th))
    out[:, :] = np.eye(3) - 0.5 * K + c * (K @ K)


@njit(cache=True)
def pose_coordinates(R, theta, kind, dof, nax, q, M):
    """Pose coordinates q (ND) of the prior (AXES: theta; ball joints: rotation vector of the local rotation) and
    their derivative M (ND, ND, block diagonal) with respect to the solver step D; the root rows stay zero."""
    q[:] = 0.0
    M[:, :] = 0.0
    B = np.empty((3, 3))
    for j in range(1, NJ):
        k = kind[j]
        d = dof[j]
        if k == FIXED or dof[j] == dof[PARENTS[j]]:
            continue
        if k == BALL:
            v = rot_log(R[j])
            left_jacobian_inv(v, B)
            for i in range(3):
                q[d + i] = v[i]
                for c in range(3):
                    M[d + i, d + c] = B[i, c]
        elif k == AXES:
            for i in range(nax[j]):
                q[d + i] = theta[j, i]
                M[d + i, d + i] = 1.0


@njit(cache=True)
def prior_term(q, M, mean, prec, const, w, tau, H, g):
    """Pose prior of the most likely mixture component (e: pose coordinates minus its mean, s = sqrt(e' P e) its
    Mahalanobis distance), linearized through M, added to H and g:
    tau = 0: w/2 s^2 (the component's -log-likelihood);
    tau > 0: w/2 max(0, s - tau)^2, zero inside the radius tau: only poses outside what AMASS covers are pulled back
    (Hessian majorized by w (1 - tau/s) P). Returns the component (-1: none)."""
    C = mean.shape[0]
    if C == 0 or w <= 0.0:
        return -1
    P = mean.shape[1]
    off = len(q) - P
    e = np.empty(P)
    best, kb = np.inf, -1
    for c in range(C):
        for i in range(P):
            e[i] = q[off + i] - mean[c, i]
        f = 0.5 * (e @ (prec[c] @ e)) + const[c]
        if f < best:
            best, kb = f, c
    for i in range(P):
        e[i] = q[off + i] - mean[kb, i]
    Pe = prec[kb] @ e
    f = w
    if tau > 0.0:
        sd = math.sqrt(max(e @ Pe, 0.0))
        if sd <= tau:
            return kb
        f = w * (1.0 - tau / sd)
    Mp = np.ascontiguousarray(M[off:, off:])
    PM = prec[kb] @ Mp
    H[off:, off:] += f * (Mp.T @ PM)
    g[off:] += f * (Mp.T @ Pe)
    return kb


@njit(cache=True)
def fit_person(rest, kind, dof, nax, axes, hinge_lo, hinge_hi, kp_frame, kp_off, cap_frame, cap_a, cap_b, cap_r, pairs,
               lim_joint, lim_kind, lim_b, lim_n, lim_c, lim_lo, lim_hi, vel, acc,
               pri_mean, pri_prec, pri_const, pri_w, pri_tau,
               X, A, valid,
               R, theta, t,
               Rprev, thprev, tprev, aprev, has_prev, has_prev2, dt, dt_prev,
               n_iter, trust_rot, trust_pos, cauchy_c, prior_rot, prior_pos, coll_scale, coll_margin, use_coll,
               out_kp, out_a, out_w, out_info, out_H):
    """One step of one person. X (V, K, 3) views, A (V, K, 3, 3) their information matrices, valid (V, K).
    R (22,3,3) / theta (22,3) (AXES coordinates) / t (3): pose, updated in place (start: the prediction). out_kp (K, 3) model keypoints,
    out_a (ND) displacement from the previous pose, out_w (V, K) final robust weights, out_info (4): iterations,
    QP iterations, active limit rows, active collision rows (last iteration); out_H (ND, ND): Hessian of the data term
    alone at the last iteration (the information the views give on each degree of freedom: Kalman measurement noise)."""
    ND = len(vel)
    V = X.shape[0]
    K = X.shape[1]
    W = np.empty((NJ, 3, 3))
    o = np.empty((NJ, 3))
    Jk = np.zeros((3, ND))
    J2 = np.zeros((3, ND))
    a = np.zeros(ND)
    apred = np.zeros(ND)
    if has_prev2 and dt_prev > 0:
        ratio = min(dt / dt_prev, 2.0)
        for i in range(ND):
            apred[i] = aprev[i] * ratio
    n_lim = 0
    for r in range(len(lim_joint)):
        n_lim += 2 if lim_kind[r] == 1 else 1
    max_rows = n_lim + len(pairs)
    G = np.zeros((max_rows, ND))
    h = np.zeros(max_rows)
    rho = np.zeros(max_rows)
    lo = np.empty(ND)
    hi = np.empty(ND)
    pts = np.empty((K, 3))
    qv = np.zeros(ND)
    Mq = np.zeros((ND, ND))
    qp_its = 0
    n_act_lim = 0
    n_act_coll = 0
    for it in range(n_iter):
        forward(R, t, rest, W, o)
        if has_prev:
            displacement(R, t, theta, Rprev, tprev, thprev, kind, dof, nax, a)
        H = np.zeros((ND, ND))
        g = np.zeros(ND)
        # data term
        for k in range(K):
            f = kp_frame[k]
            if f < 0:
                continue
            any_v = False
            for v in range(V):
                if valid[v, k]:
                    any_v = True
                    break
            if not any_v:
                continue
            p = o[f] + W[f] @ kp_off[k]
            pts[k] = p
            I = np.zeros((3, 3))
            bv = np.zeros(3)
            for v in range(V):
                if not valid[v, k]:
                    out_w[v, k] = 0.0
                    continue
                r = X[v, k] - p
                Ar = A[v, k] @ r
                m2 = r @ Ar
                w = 1.0 / (1.0 + m2 / (cauchy_c * cauchy_c))
                out_w[v, k] = w
                I += w * A[v, k]
                bv += w * Ar
            point_jacobian(f, p, W, o, kind, dof, nax, axes, theta, Jk)
            JtI = Jk.T @ I
            H += JtI @ Jk
            g -= Jk.T @ bv
        out_H[:, :] = H
        # prior: constant velocity (holds the joints without measurements)
        if has_prev:
            for j in range(NJ):
                k = kind[j]
                if k == FIXED:
                    continue
                d = dof[j]
                n = 6 if k == ROOT else 3 if k == BALL else nax[j]
                if j > 0 and dof[j] == dof[PARENTS[j]]:
                    continue   # joint sharing its parent's rotation (spine, neck): counted once
                for i in range(n):
                    lam = prior_pos if (k == ROOT and i >= 3) else prior_rot
                    H[d + i, d + i] += lam
                    g[d + i] += lam * (a[d + i] - apred[d + i])
        # learned pose prior (prior.py): the closest component of the mixture
        if pri_w > 0.0:
            pose_coordinates(R, theta, kind, dof, nax, qv, Mq)
            prior_term(qv, Mq, pri_mean, pri_prec, pri_const, pri_w, pri_tau, H, g)
        # Levenberg-Marquardt damping: keeps the QP well posed on degrees of freedom the keypoints barely see
        for i in range(ND):
            H[i, i] += 1e-3 * H[i, i] + 1e-2
        # boxes: trust region, velocity / acceleration, hinge limits
        for j in range(NJ):
            k = kind[j]
            if k == FIXED:
                continue
            d = dof[j]
            n = 6 if k == ROOT else 3 if k == BALL else nax[j]
            for i in range(n):
                tr = trust_pos if (k == ROOT and i >= 3) else trust_rot
                l, u = -tr, tr
                if has_prev:
                    vl, vu = -vel[d + i] * dt - a[d + i], vel[d + i] * dt - a[d + i]
                    if has_prev2:
                        al = apred[d + i] - acc[d + i] * dt * dt - a[d + i]
                        au = apred[d + i] + acc[d + i] * dt * dt - a[d + i]
                        if max(vl, al) <= min(vu, au):
                            vl, vu = max(vl, al), min(vu, au)
                    if max(l, vl) <= min(u, vu):
                        l, u = max(l, vl), min(u, vu)
                    else:   # already outside (should not happen): move back towards the range
                        l, u = (vl, vl) if vl > u else (vu, vu)
                        l, u = max(l, -tr), min(u, tr)
                        if l > u:
                            l, u = u, l
                if k == AXES:
                    hl, hu = hinge_lo[j, i] - theta[j, i], hinge_hi[j, i] - theta[j, i]
                    if max(l, hl) <= min(u, hu):
                        l, u = max(l, hl), min(u, hu)
                    else:   # the anatomy wins over the velocity limit
                        l, u = (hl, min(hl + tr, hu)) if hl > u else (max(hu - tr, hl), hu)
                lo[d + i], hi[d + i] = l, u
        # rows: joint limits
        nr = 0
        for r in range(len(lim_joint)):
            j = lim_joint[r]
            d = dof[j]
            dirv = R[j] @ lim_b[r]
            if lim_kind[r] == 0:
                nn = lim_n[r]
                hv = lim_c[r] - nn @ dirv
                if hv < -LIMIT_MARGIN:
                    continue   # far from the limit
                G[nr, :] = 0.0
                G[nr, d] = dirv[1] * nn[2] - dirv[2] * nn[1]
                G[nr, d + 1] = dirv[2] * nn[0] - dirv[0] * nn[2]
                G[nr, d + 2] = dirv[0] * nn[1] - dirv[1] * nn[0]
                if abs(G[nr, d]) + abs(G[nr, d + 1]) + abs(G[nr, d + 2]) < 1e-9:
                    continue   # no first-order effect here (bone along n)
                h[nr] = hv
                rho[nr] = RHO_LIMIT
                nr += 1
            else:
                tw = twist_angle(R[j], lim_b[r])
                if tw - lim_lo[r] < TWIST_MARGIN:
                    G[nr, :] = 0.0
                    for i in range(3):
                        G[nr, d + i] = dirv[i]
                    h[nr] = lim_lo[r] - tw
                    rho[nr] = RHO_LIMIT
                    nr += 1
                if lim_hi[r] - tw < TWIST_MARGIN:
                    G[nr, :] = 0.0
                    for i in range(3):
                        G[nr, d + i] = -dirv[i]
                    h[nr] = tw - lim_hi[r]
                    rho[nr] = RHO_LIMIT
                    nr += 1
        n_lim_rows = nr
        # rows: self-collision of the capsule pairs that are close
        if use_coll:
            for q in range(len(pairs)):
                c1, c2 = pairs[q, 0], pairs[q, 1]
                f1, f2 = cap_frame[c1], cap_frame[c2]
                a1 = o[f1] + W[f1] @ cap_a[c1]
                b1 = o[f1] + W[f1] @ cap_b[c1]
                a2 = o[f2] + W[f2] @ cap_a[c2]
                b2 = o[f2] + W[f2] @ cap_b[c2]
                s, u = closest_segments(a1, b1, a2, b2)
                p1 = a1 + s * (b1 - a1)
                p2 = a2 + u * (b2 - a2)
                dv = p1 - p2
                dist = math.sqrt(dv @ dv)
                need = coll_scale * (cap_r[c1] + cap_r[c2])
                if dist > need + coll_margin or dist < 1e-6:
                    continue
                nvec = dv / dist
                point_jacobian(f1, p1, W, o, kind, dof, nax, axes, theta, Jk)
                point_jacobian(f2, p2, W, o, kind, dof, nax, axes, theta, J2)
                G[nr] = nvec @ (Jk - J2)
                h[nr] = need - dist
                rho[nr] = RHO_COLL
                nr += 1
        D = np.zeros(ND)
        qp_its += qp_solve(H, g, lo, hi, G, h, rho, nr, D)
        n_act_lim = 0
        n_act_coll = 0
        for r in range(nr):
            if h[r] - G[r] @ D > -1e-6:
                if r < n_lim_rows:
                    n_act_lim += 1
                else:
                    n_act_coll += 1
        apply_step(D, R, t, theta, kind, dof, nax, axes)
        if np.max(np.abs(D)) < 1e-5:
            break
    forward(R, t, rest, W, o)
    for k in range(K):
        f = kp_frame[k]
        if f < 0:
            out_kp[k, 0] = np.nan
            out_kp[k, 1] = np.nan
            out_kp[k, 2] = np.nan
        else:
            out_kp[k] = o[f] + W[f] @ kp_off[k]
    if has_prev:
        displacement(R, t, theta, Rprev, tprev, thprev, kind, dof, nax, out_a)
    out_info[0] = it + 1
    out_info[1] = qp_its
    out_info[2] = n_act_lim
    out_info[3] = n_act_coll


@njit(cache=True)
def joint_positions(R, t, rest, o):
    W = np.empty((NJ, 3, 3))
    forward(R, t, rest, W, o)


@njit(cache=True)
def information(X, C, CEN, lat, dep0, dep2, model_sigma, A):
    """Information matrices A (V, K, 3, 3) of the views X (V, K, 3) with confidences C (V, K) (0 = not measured) seen
    from the camera centres CEN (V, 3) (NaN = unknown: isotropic noise): the `ray` fusion's RGB-D noise model, plus
    model_sigma^2 for the keypoint/joint mismatch."""
    V, K = C.shape
    ms2 = model_sigma * model_sigma
    A[:] = 0.0
    for v in range(V):
        known = not math.isnan(CEN[v, 0])
        for k in range(K):
            c = C[v, k]
            if not (c > 0.0):
                continue
            if not known:
                s = dep0 + dep2 * 9.0
                iso = c / (s * s + ms2)
                A[v, k, 0, 0] = iso
                A[v, k, 1, 1] = iso
                A[v, k, 2, 2] = iso
                continue
            d0, d1, d2 = X[v, k, 0] - CEN[v, 0], X[v, k, 1] - CEN[v, 1], X[v, k, 2] - CEN[v, 2]
            dep = max(math.sqrt(d0 * d0 + d1 * d1 + d2 * d2), 0.3)
            u = (d0 / dep, d1 / dep, d2 / dep)
            sl = max(lat * dep, 1e-3)
            sd = dep0 + dep2 * dep * dep
            il = c / (sl * sl + ms2)
            idp = c / (sd * sd + ms2)
            for a in range(3):
                for b in range(3):
                    uu = u[a] * u[b]
                    A[v, k, a, b] = (idp - il) * uu + (il if a == b else 0.0)


@njit(cache=True)
def keypoints(R, t, rest, kp_frame, kp_off, out):
    """Model keypoints (K, 3) of the pose (R, t) (NaN for the keypoints without a frame)."""
    W = np.empty((NJ, 3, 3))
    o = np.empty((NJ, 3))
    forward(R, t, rest, W, o)
    for k in range(len(kp_frame)):
        f = kp_frame[k]
        if f < 0:
            out[k, 0] = np.nan
            out[k, 1] = np.nan
            out[k, 2] = np.nan
        else:
            out[k] = o[f] + W[f] @ kp_off[k]


@njit(cache=True)
def kalman_step(Rf, thf, tf, vf, Pf, R, theta, t, rvar, qd, dt, kind, dof, nax, axes, hinge_lo, hinge_hi):
    """Constant-velocity Kalman filter of the pose, one independent filter per degree of freedom on its displacement
    (rotation vector in the parent frame for ball joints and the root, coordinate for AXES joints, translation).
    State: filtered pose (Rf, thf, tf) and velocity vf (ND); Pf (ND, 2, 2) covariances. Measurement: the fitted pose
    (R, theta, t) with variances rvar (ND); qd (ND): white-acceleration spectral densities. Updated in place."""
    ND = len(vf)
    D = vf * dt
    apply_step(D, Rf, tf, thf, kind, dof, nax, axes)
    dt2 = dt * dt
    for i in range(ND):
        p00, p01, p11 = Pf[i, 0, 0], Pf[i, 0, 1], Pf[i, 1, 1]
        q = qd[i]
        p00 = p00 + 2 * dt * p01 + dt2 * p11 + q * dt2 * dt / 3.0
        p01 = p01 + dt * p11 + q * dt2 / 2.0
        p11 = p11 + q * dt
        Pf[i, 0, 0], Pf[i, 0, 1], Pf[i, 1, 0], Pf[i, 1, 1] = p00, p01, p01, p11
    z = np.zeros(ND)
    displacement(R, t, theta, Rf, tf, thf, kind, dof, nax, z)
    dx = np.zeros(ND)
    for i in range(ND):
        p00, p01, p11 = Pf[i, 0, 0], Pf[i, 0, 1], Pf[i, 1, 1]
        S = p00 + rvar[i]
        k0, k1 = p00 / S, p01 / S
        dx[i] = k0 * z[i]
        vf[i] += k1 * z[i]
        Pf[i, 0, 0] = (1 - k0) * p00
        Pf[i, 0, 1] = (1 - k0) * p01
        Pf[i, 1, 0] = Pf[i, 0, 1]
        Pf[i, 1, 1] = p11 - k1 * p01
    apply_step(dx, Rf, tf, thf, kind, dof, nax, axes)
    for j in range(NJ):   # AXES coordinates within their ranges
        if kind[j] == AXES:
            for i in range(nax[j]):
                if thf[j, i] < hinge_lo[j, i]:
                    thf[j, i] = hinge_lo[j, i]
                    vf[dof[j] + i] = max(vf[dof[j] + i], 0.0)
                elif thf[j, i] > hinge_hi[j, i]:
                    thf[j, i] = hinge_hi[j, i]
                    vf[dof[j] + i] = min(vf[dof[j] + i], 0.0)
            Rf[j] = axes_rot(axes[j], nax[j], thf[j])
