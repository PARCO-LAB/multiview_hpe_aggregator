"""Pose and motion prior of the skeleton fit, learned from AMASS (SMPL-X neutral, stage II).

    python -m bevibe_agg.body.prior convert --amass ~/nas/dataset/AMASS --smplx-model SMPLX_NEUTRAL.npz --out DIR
    python -m bevibe_agg.body.prior train --data DIR --out body_prior.npz [--components 16]
    python -m bevibe_agg.body.prior hands-convert --amass ~/nas/dataset/AMASS --smplx-model ... --out HDIR
    python -m bevibe_agg.body.prior hands-train --data HDIR --out hand_prior.npz

`convert` turns every kept sequence into the solver's coordinates (model.py: AXES joint coordinates within their
ranges, ball joints as rotation vectors, the tied spine / neck as in fit.py) at 30 Hz, plus the per-step
displacement of every degree of freedom (what the velocity limits bound). `train` learns from them:

- the speed and acceleration limits of each degree of freedom (a high percentile of |displacement| / dt and of its
  change / dt^2), in place of COMETH's table;
- a Gaussian mixture on the 32 pose coordinates (root excluded), full covariance: a union of local subspaces (its
  principal directions) with the spread around them, i.e. a dictionary of poses with soft membership. The solver
  adds -log of its best component as a quadratic term (fit.py, solver.fit_person).

`hands-*`: the hands are not measured (Halpe26 stops at the wrist), so their pose is predicted from the body: a
regression from the 32 pose coordinates and their velocities to the 90 hand coordinates (pose_hand, relative to the
flat hand as SMPL-X with flat_hand_mean), learned on the AMASS subsets whose hands move (HAND_SUBSETS; elsewhere
MoSh leaves them at a fixed relaxed pose). Plausible, not measured.

AMASS and the prior derived from it are for research only, like SMPL-X: the .npz is loaded from a path
(`body.prior`), never committed.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

from .model import AXES, BALL, DOFS, NECK, HEAD, NJ, ROOT, BodyModel

# AMASS subsets close to the use case (working, walking, bending, lifting, handling objects); dance, sport, yoga,
# extreme range of motion and jumping exercises are left out (DanceDB, SFU, BMLhandball, MOYO, PosePrior, DFaust,
# SSM, MoSh).
SUBSETS = ['ACCAD', 'BMLmovi', 'BMLrub', 'CMU', 'CNRS', 'EKUT', 'Eyes_Japan_Dataset', 'GRAB', 'HDM05', 'HUMAN4D',
           'HumanEva', 'KIT', 'LARa', 'SOMA', 'TCDHands', 'TotalCapture', 'Transitions', 'WEIZMANN']
FPS = 30.0
HAND_SUBSETS = ['GRAB', 'TCDHands', 'MOYO_smplx_neutral']


# ---- rotations, vectorized ----------------------------------------------------------------------------------------
def rot_exp(v):
    """(..., 3) rotation vectors -> (..., 3, 3)."""
    th = np.linalg.norm(v, axis=-1)[..., None, None]
    K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    K[..., 1, 0], K[..., 2, 0], K[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    A = np.where(small, 1.0, np.sin(ths) / ths)
    B = np.where(small, 0.5, (1 - np.cos(ths)) / (ths * ths))
    return np.eye(3) + A * K + B * (K @ K)


def rot_log(R):
    """(..., 3, 3) -> (..., 3) rotation vectors (through the quaternion: robust near pi)."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    q = np.zeros(R.shape[:-2] + (4,))
    # Shepperd: pick the largest of w, x, y, z
    cand = np.stack([tr, R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], -1)
    k = cand.argmax(-1)
    for c in range(4):
        m = k == c
        if not m.any():
            continue
        r = R[m]
        if c == 0:
            s = np.sqrt(np.maximum(r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2] + 1.0, 1e-12)) * 2
            q[m] = np.stack([0.25 * s, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s,
                             (r[:, 1, 0] - r[:, 0, 1]) / s], -1)
        elif c == 1:
            s = np.sqrt(np.maximum(1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2], 1e-12)) * 2
            q[m] = np.stack([(r[:, 2, 1] - r[:, 1, 2]) / s, 0.25 * s, (r[:, 0, 1] + r[:, 1, 0]) / s,
                             (r[:, 0, 2] + r[:, 2, 0]) / s], -1)
        elif c == 2:
            s = np.sqrt(np.maximum(1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2], 1e-12)) * 2
            q[m] = np.stack([(r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, 0.25 * s,
                             (r[:, 1, 2] + r[:, 2, 1]) / s], -1)
        else:
            s = np.sqrt(np.maximum(1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1], 1e-12)) * 2
            q[m] = np.stack([(r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s,
                             (r[:, 1, 2] + r[:, 2, 1]) / s, 0.25 * s], -1)
    q *= np.where(q[..., :1] < 0, -1.0, 1.0)
    n = np.linalg.norm(q[..., 1:], axis=-1)
    ang = 2 * np.arctan2(n, q[..., 0])
    scale = np.where(n < 1e-12, 2.0, ang / np.maximum(n, 1e-12))
    return q[..., 1:] * scale[..., None]


def axes_coordinates(R, axes, n):
    """Coordinates (..., 3) of an AXES joint with n signed basis axes (rows of axes) whose rotation is R (..., 3, 3):
    closed-form Tait-Bryan decomposition R = Rot(a1, q1) Rot(a2, q2) Rot(a3, q3). A joint with fewer axes uses the
    missing basis axis as the last one and drops its coordinate (the closest rotation of the joint, to first order)."""
    idx, sgn = [], []
    for i in range(n):
        a = axes[i]
        j = int(np.argmax(np.abs(a)))
        assert abs(abs(a[j]) - 1.0) < 1e-9, 'axes must be signed basis vectors'
        idx.append(j)
        sgn.append(np.sign(a[j]))
    out = np.zeros(R.shape[:-2] + (3,))
    if n == 1:
        out[..., 0] = rot_log(R)[..., idx[0]] * sgn[0]
        return out
    if n == 2:
        idx.append(3 - idx[0] - idx[1])
        sgn.append(1.0)
    i, j, k = idx
    par = 1.0 if (j - i) % 3 == 1 else -1.0   # cyclic (x, y, z) order or not
    b = np.arcsin(np.clip(par * R[..., i, k], -1.0, 1.0))
    a = np.arctan2(-par * R[..., j, k], R[..., k, k])
    c = np.arctan2(-par * R[..., i, j], R[..., i, i])
    out[..., 0], out[..., 1], out[..., 2] = a * sgn[0], b * sgn[1], c * sgn[2]
    if n == 2:
        out[..., 2] = 0.0
    return out


def axes_rot(axes, n, q):
    """(..., 3) coordinates -> (..., 3, 3) rotation Rot(a1, q1) ... Rot(an, qn)."""
    R = np.broadcast_to(np.eye(3), q.shape[:-1] + (3, 3)).copy()
    for i in range(n):
        R = R @ rot_exp(q[..., i:i + 1] * axes[i])
    return R


def fit_coordinates(R, axes, n, lo, hi, iters=6):
    """Coordinates of an AXES joint closest to R (least squares on the rotation error, within [lo, hi]): the closed
    form, refined by Gauss-Newton when the joint has fewer than 3 axes (then R is not exactly reachable)."""
    q = axes_coordinates(R, axes, n)
    q[..., :n] = np.clip(q[..., :n], lo[:n], hi[:n])
    if n == 3:
        return q
    for _ in range(iters):
        err = rot_log(np.swapaxes(axes_rot(axes, n, q), -1, -2) @ R)
        J = np.zeros(q.shape[:-1] + (3, n))
        for i in range(n):
            dq = q.copy()
            dq[..., i] += 1e-6
            J[..., i] = (err - rot_log(np.swapaxes(axes_rot(axes, n, dq), -1, -2) @ R)) / 1e-6
        JtJ = np.swapaxes(J, -1, -2) @ J + 1e-9 * np.eye(n)
        step = np.linalg.solve(JtJ, (np.swapaxes(J, -1, -2) @ err[..., None]))[..., 0]
        q[..., :n] = np.clip(q[..., :n] + step, lo[:n], hi[:n])
    return q


# ---- AMASS -> solver coordinates ----------------------------------------------------------------------------------
class Layout:
    """Where each degree of freedom of the solver comes from (model.DOFS order)."""

    def __init__(self, model: BodyModel):
        self.model = model
        self.groups = []   # (first dof, kind, joint, n)
        k = 0
        for name, joints, kd, coords in DOFS:
            n = 6 if kd == ROOT else 3 if kd == BALL else len(coords)
            self.groups.append((k, kd, joints[0], n, name))
            k += n
        self.nd = k
        self.pose_dofs = np.arange(6, k)   # the prior's coordinates: everything but the root


def local_rotations(pose_body, root_orient):
    """(T, 63), (T, 3) -> (T, 22, 3, 3) local rotations with the solver's tied joints (fit.py._init_pose)."""
    T = len(pose_body)
    rv = np.concatenate([root_orient[:, None], pose_body.reshape(T, 21, 3)], 1)
    R = rot_exp(rv)
    spine = R[:, 3] @ R[:, 6] @ R[:, 9]
    Rs = rot_exp(rot_log(spine) / 3.0)
    R[:, 3] = R[:, 6] = R[:, 9] = Rs
    half = rot_exp(0.5 * rot_log(R[:, NECK] @ R[:, HEAD]))
    R[:, NECK] = R[:, HEAD] = half
    return R


def coordinates(R, trans, lay: Layout):
    """Pose coordinates (T, ND) (root: rotation vector, translation) and per-step displacements (T-1, ND)."""
    m = lay.model
    T = len(R)
    q = np.zeros((T, lay.nd))
    disp = np.zeros((T - 1, lay.nd))
    for d0, kd, j, n, _ in lay.groups:
        if kd == ROOT:
            q[:, d0:d0 + 3] = rot_log(R[:, 0])
            q[:, d0 + 3:d0 + 6] = trans
            disp[:, d0:d0 + 3] = rot_log(R[1:, 0] @ np.swapaxes(R[:-1, 0], -1, -2))
            disp[:, d0 + 3:d0 + 6] = np.diff(trans, axis=0)
        elif kd == BALL:
            q[:, d0:d0 + 3] = rot_log(R[:, j])
            disp[:, d0:d0 + 3] = rot_log(R[1:, j] @ np.swapaxes(R[:-1, j], -1, -2))
        else:
            c = fit_coordinates(R[:, j], m.axes[j], n, m.hinge_lo[j], m.hinge_hi[j])[:, :n]
            q[:, d0:d0 + n] = c
            disp[:, d0:d0 + n] = np.diff(c, axis=0)
    return q, disp


def convert(args):
    model = BodyModel(args.smplx_model)
    lay = Layout(model)
    os.makedirs(args.out, exist_ok=True)
    for sub in args.subsets:
        out = os.path.join(args.out, sub + '.npz')
        if os.path.exists(out):
            continue
        files = sorted(glob.glob(os.path.join(args.amass, sub, '**', '*_stageii.npz'), recursive=True))
        Q, Dsp, seq = [], [], []
        t0 = time.time()
        for f in files:
            try:
                d = np.load(f, allow_pickle=True)
                if 'pose_body' not in d.files:
                    continue
                fps = float(d['mocap_frame_rate'])
                step = max(1, int(round(fps / FPS)))
                pb, ro, tr = d['pose_body'][::step], d['root_orient'][::step], d['trans'][::step]
            except Exception as e:   # noqa: BLE001 - a broken file is skipped
                print('skip %s: %s' % (f, e), file=sys.stderr)
                continue
            if len(pb) < 3:
                continue
            q, disp = coordinates(local_rotations(pb.astype(np.float64), ro.astype(np.float64)), tr, lay)
            Q.append(q.astype(np.float32))
            Dsp.append(disp.astype(np.float32))
            seq.append(len(q))
        np.savez(out, q=np.concatenate(Q), disp=np.concatenate(Dsp), seq=np.array(seq), fps=FPS)
        print('%-20s %5d sequences %8d frames  %.0f s' % (sub, len(seq), sum(seq), time.time() - t0), flush=True)


def hands_convert(args):
    model = BodyModel(args.smplx_model)
    lay = Layout(model)
    os.makedirs(args.out, exist_ok=True)
    for sub in args.subsets:
        out = os.path.join(args.out, sub + '.npz')
        if os.path.exists(out):
            continue
        files = sorted(glob.glob(os.path.join(args.amass, sub, '**', '*_stageii.npz'), recursive=True))
        Q, V, Hd, seq = [], [], [], []
        t0 = time.time()
        for f in files:
            try:
                d = np.load(f, allow_pickle=True)
                fps = float(d['mocap_frame_rate'])
                step = max(1, int(round(fps / FPS)))
                pb, ro, tr = d['pose_body'][::step], d['root_orient'][::step], d['trans'][::step]
                ph = d['pose_hand'][::step]
            except Exception as e:   # noqa: BLE001 - a broken file is skipped
                print('skip %s: %s' % (f, e), file=sys.stderr)
                continue
            if len(pb) < 3 or np.allclose(ph, ph[:1], atol=1e-6):
                continue   # hands not captured
            q, disp = coordinates(local_rotations(pb.astype(np.float64), ro.astype(np.float64)), tr, lay)
            vel = np.concatenate([disp[:1], disp]) * FPS   # velocity of each frame (backward difference)
            Q.append(q[:, 6:].astype(np.float32))
            V.append(vel[:, 6:].astype(np.float32))
            Hd.append(ph.astype(np.float32))
            seq.append(len(q))
        np.savez(out, q=np.concatenate(Q), vel=np.concatenate(V), hand=np.concatenate(Hd), seq=np.array(seq))
        print('%-20s %5d sequences %8d frames  %.0f s' % (sub, len(seq), sum(seq), time.time() - t0), flush=True)


# ---- training -----------------------------------------------------------------------------------------------------
def train(args):
    from sklearn.mixture import GaussianMixture
    files = sorted(glob.glob(os.path.join(args.data, '*.npz')))
    dt = 1.0 / FPS
    # float32 and one subset at a time: all of AMASS is ~7 M frames
    disp, acc, X, nseq, nframes, nd = [], [], [], 0, 0, None
    for f in files:
        p = np.load(f)
        q, d, seq = p['q'], p['disp'].astype(np.float32), p['seq']
        nd = q.shape[1]
        ends = np.cumsum(seq - 1)
        same = np.ones(max(len(d) - 1, 0), dtype=bool)
        same[ends[:-1] - 1] = False   # consecutive displacements of the same sequence
        acc.append(np.abs(d[1:] - d[:-1])[same])
        disp.append(np.abs(d))
        X.append(q[::args.stride, 6:].astype(np.float64))
        nseq += len(seq)
        nframes += len(q)
        del p, q, d
    disp = np.concatenate(disp)
    acc = np.concatenate(acc)
    vel_lim = np.array([np.percentile(disp[:, i], args.percentile) for i in range(nd)]) / dt
    acc_lim = np.array([np.percentile(acc[:, i], args.percentile) for i in range(nd)]) / dt ** 2
    del disp, acc
    print('%d frames from %d sequences; limits at the %.1f percentile' % (nframes, nseq, args.percentile))
    # pose mixture on the non-root coordinates, on a subsample (consecutive frames are near duplicates)
    X = np.concatenate(X)
    rng = np.random.default_rng(0)
    if len(X) > args.max_samples:
        X = X[rng.choice(len(X), args.max_samples, replace=False)]
    t0 = time.time()
    gmm = GaussianMixture(args.components, covariance_type='full', reg_covar=args.reg, max_iter=200,
                          random_state=0).fit(X)
    print('mixture: %d components on %d poses, %.0f s, mean log-likelihood %.2f' % (
        args.components, len(X), time.time() - t0, gmm.score(X)))
    prec = np.linalg.inv(gmm.covariances_)
    logdet = np.linalg.slogdet(gmm.covariances_)[1]
    # cost of component k: 1/2 d' P_k d + c_k, c_k = -log w_k + 1/2 log det Sigma_k (constant terms dropped)
    const = -np.log(gmm.weights_) + 0.5 * logdet
    np.savez(args.out, mean=gmm.means_, prec=prec, const=const, vel=vel_lim, acc=acc_lim, nd=nd,
             percentile=args.percentile, subsets=np.array([os.path.basename(f)[:-4] for f in files]))
    print('-> %s' % args.out)


def hands_train(args):
    """Hand regressor: standardized features (pose coordinates, velocities) -> pose_hand, a small MLP (or linear with
    --hidden 0), chosen on held-out sequences against the constant mean."""
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(args.data, '*.npz')))]
    X = np.concatenate([np.concatenate([p['q'], np.clip(p['vel'], -args.vmax, args.vmax)], 1) for p in parts])
    Y = np.concatenate([p['hand'] for p in parts]).astype(np.float64)
    seq = np.concatenate([p['seq'] for p in parts])
    sid = np.repeat(np.arange(len(seq)), seq)
    rng = np.random.default_rng(0)
    test = np.isin(sid, rng.choice(len(seq), len(seq) // 10, replace=False))
    X = X.astype(np.float64)
    mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-6
    Z = (X - mu) / sd
    tr = np.flatnonzero(~test)[::args.stride]
    ymean = Y[~test].mean(0)

    def err(P):   # mean rotation-vector error per hand joint, degrees
        return np.degrees(np.linalg.norm((P - Y[test]).reshape(-1, 30, 3), axis=2).mean())

    def motion(P):   # how much the prediction moves along time vs the data (per-sequence std, mean)
        ids = sid[test]
        s_p = np.mean([P[ids == i].std(0).mean() for i in np.unique(ids)])
        s_y = np.mean([Y[test][ids == i].std(0).mean() for i in np.unique(ids)])
        return s_p / s_y

    print('%d frames (%d sequences), %d test frames; training on %d' % (len(X), len(seq), test.sum(), len(tr)))
    print('constant mean        %5.1f deg' % err(np.broadcast_to(ymean, Y[test].shape)))
    lin = Ridge(alpha=1.0).fit(Z[tr], Y[tr])
    Pl = lin.predict(Z[test])
    print('linear               %5.1f deg  motion %.2f' % (err(Pl), motion(Pl)))
    layers = [(lin.coef_.T, lin.intercept_)]
    if args.hidden:
        t0 = time.time()
        mlp = MLPRegressor((args.hidden, args.hidden), alpha=args.alpha, max_iter=60, early_stopping=True,
                           random_state=0).fit(Z[tr], Y[tr] - ymean)
        Pm = mlp.predict(Z[test]) + ymean
        print('mlp %3d x 2          %5.1f deg  motion %.2f  (%.0f s)' % (args.hidden, err(Pm), motion(Pm),
                                                                   time.time() - t0))
        if err(Pm) < err(Pl):
            layers = list(zip(mlp.coefs_, mlp.intercepts_))
            layers[-1] = (layers[-1][0], layers[-1][1] + ymean)
    out = dict(mu=mu, sd=sd, vmax=args.vmax, nlayers=len(layers))
    for i, (W, b) in enumerate(layers):
        out['W%d' % i], out['b%d' % i] = W, b
    np.savez(args.out, **out)
    print('-> %s (%d layers)' % (args.out, len(layers)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('convert')
    c.add_argument('--amass', required=True)
    c.add_argument('--smplx-model', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--subsets', nargs='+', default=SUBSETS)
    h = sp.add_parser('hands-convert')
    h.add_argument('--amass', required=True)
    h.add_argument('--smplx-model', required=True)
    h.add_argument('--out', required=True)
    h.add_argument('--subsets', nargs='+', default=HAND_SUBSETS)
    ht = sp.add_parser('hands-train')
    ht.add_argument('--data', required=True)
    ht.add_argument('--out', required=True)
    ht.add_argument('--hidden', type=int, default=128, help='MLP width (0: linear only)')
    ht.add_argument('--alpha', type=float, default=1e-3)
    ht.add_argument('--stride', type=int, default=2)
    ht.add_argument('--vmax', type=float, default=10.0, help='velocity features clipped to this (rad/s, m/s)')
    t = sp.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--components', type=int, default=16)
    t.add_argument('--percentile', type=float, default=99.5)
    t.add_argument('--stride', type=int, default=4, help='pose subsampling for the mixture (30 Hz / stride)')
    t.add_argument('--max-samples', type=int, default=400000)
    t.add_argument('--reg', type=float, default=1e-4)
    args = ap.parse_args()
    {'convert': convert, 'train': train, 'hands-convert': hands_convert, 'hands-train': hands_train}[args.cmd](args)


if __name__ == '__main__':
    main()
