"""Cotton (2025), arXiv:2502.06486: a variational posterior over the joint angles of one person, from the 2D detections of
several calibrated cameras. The method of Cotton (2024), arXiv:2402.17192, is the deterministic version of the same model.

    ~/.cache/paper/cotton/.venv/bin/python bench/paper/methods/cotton.py <scene> --net vitpose --kind 2d [--cameras all|k6+k10]
        [--steps 30000] [--min-freq 80] [--max-ticks N] [--label cotton] [--missing]

Writes results/<scene>/<label>__<net>__2d__<cameras>.npz (pose of the 12 joints, the mean of the posterior: the predicted
position of each keypoint, learned offsets included) and the same rows with the covariance of each joint (m^2) in
.cov.npz (tick, id, cov N x 12 x 3 x 3), from 250 samples of the angles at each tick. One person per scene (id 0).

Origin of the code
- Reused from MonocularBiomechanics (IntelligentSensingAndRehabilitation, AGPL-3.0, the code of Peiffer et al. 2025 and of
  Cotton 2024), read from COTTON_SRC (default ~/.cache/paper/cotton/src_mb), not copied into this repository:
  the MuJoCo humanoid of the papers (monocular_demos/biomechanics_mjx/data/humanoid/humanoid_torque.xml: 40 generalised
  coordinates, 6 of them the pelvis, 34 with limits, 87 sites: the MOVI markers), the forward kinematics and the scale
  mixer with its 8 body scales (forward_kinematics.py: ForwardKinematics, scale_model, offset_sites, build_default_scale_mixer),
  the implicit trajectory MLP with its positional encoding of time and encoding length (implicit_representation.py:
  ImplicitTrajectory, calculate_encoding_length). The forward kinematics used is mjx.kinematics: the site positions of
  mjx.forward, without the dynamics and the contacts (identical to 0.0 m on a random pose, checked; it is 0.6 ms for 12000 poses).
- Reimplemented here, as in the papers: the ELBO (Eq. 1: entropy of the Gaussian with a diagonal plus low-rank covariance,
  reparameterised samples, the keypoint likelihood of section 2.1.4, the uniform prior over the joint limits), the bilevel
  fit (scale and offsets shared by the segments of a subject, one implicit MLP per segment), the schedule of section 2.1.5
  (AdamW beta1 0.8, weight decay 1e-5, lr 1e-3 to 1e-8 exponential over the steps, 8 samples, 100 times per step, psi
  learned separately from step 7k), and the covariance of the joints by sampling (section 3.5.1).
  The cloned repository has the single-camera fit of Peiffer et al. (2025: phone attitude, a deterministic loss, a database
  of the authors), not the multiview posterior: that fit is not used, only its model and its MLP.

Differences from the paper (all forced by our data, or a choice where the paper says nothing; each one is here, not hidden)
- Keypoints: our detector gives COCO-17 (vitpose, yolo26), the paper MOVI-87 markers. The 17 keypoints are attached to the
  model sites nearest to them at the neutral pose (SITE below; the head ones are approximate), and the offsets of these
  17 sites are learned per subject. Only the sites of the keypoints enter the likelihood. The 12 output joints are COCO[5:]
  (common.JOINTS), so the output is the predicted position of the 12 keypoints, not of the MOVI markers.
- Noise score: the paper's score grows with the noise. Our confidence is 1 for a sure keypoint, so s = 1 - conf (clipped
  to [0, 1]). A keypoint under the threshold of common.SEEN is not seen (no likelihood term), as in the other methods.
- Frame rate: 15 Hz (Panoptic) and 12.5 Hz (Human3.6M) against the paper's 30 Hz. The encoding of time is the repo's rule
  with min_freq=80 Hz by default (the paper's); see --min-freq, chosen on dev_build only.
- Cameras: fixed (the calibration is given, camera extrinsics are not refined as the paper does after 10k steps).
- Detections: one per camera and tick, chosen by choose_detections(). The seed is the detection with the highest person score
  of the camera (the 'score' field of the detector). Where a camera has several detections, the one most consistent with the
  triangulation of the other cameras is kept (median reprojection error over the keypoints that the others triangulate),
  the cameras visited in turn for up to 3 rounds. The score alone mixes people across cameras when two people are in view
  (dev_build: 2 people in every tick), so the consistency decides there. Single-person scenes have one detection per camera
  and tick, so the rule does nothing there.
- Log-likelihood: exponential, sigma(s) = softplus(psi0) + softplus(psi1) s + softplus(psi2) s^2 in pixels, as the paper.
  psi starts at (2, 5, 5) px (initial choice) and is learned from psi_start = 7000 (the paper says frozen for the first 7k steps,
  while its learning is enabled at 2.5k: we follow the stated freeze).
- Prior: the paper uses an unnormalised uniform over the joint limits with 'a very low value' outside (no value given). We use
  a linear penalty of 1000 nats per radian outside the limits of the 34 joints (the pelvis has none).
- Offsets: the repo's site_offset_regularization = 100 (on the squared offsets, in metres) is kept as a weak prior on them;
  the paper has none.
- Initialisation (not in the paper): the 3D points of the keypoints are triangulated (DLT) on up to 20 ticks spread over each
  segment, their median is fitted by inverse kinematics on the 40 angles (bounds of the joints; four starts on the yaw of the
  pelvis). The MLP's last bias is set to that pose and its covariance outputs to 0.1 rad (m), the last weights to zero: the
  first posterior is the pose of the start. The ground truth is not read.
- Time points per step: 100 per segment, evenly spaced with a random phase at each step (the paper: evenly spaced).
- Segments: one implicit MLP per segment, scale and offsets shared by all the segments of the run (a run is a subject: the
  15 actions of Human3.6M S6 or S8, and the single recording of a Panoptic scene), as the paper's bilevel fit.
- Time: the method only (detection choice, initialisation, training, sampling, JAX compilation included; no data loading).
- Precision: the repo's policy (parameters float32, compute float16 in the MLP, output float32).
- One person per scene: a scene with two annotated people (Panoptic dev_build has two in every tick) gets one trajectory,
  so recall is at most one person per tick; see the report.
"""
import argparse
import os
import sys
import time
from collections import defaultdict

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')   # the GPU is shared: no pre-allocation
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                    # bench/paper, for common.py
import common as C  # noqa: E402

SRC = os.environ.get('COTTON_SRC', os.path.expanduser('~/.cache/paper/cotton/src_mb'))
sys.path.insert(0, SRC)                                      # MonocularBiomechanics, read only
import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import equinox as eqx  # noqa: E402
import optax  # noqa: E402
from mujoco import mjx  # noqa: E402
from monocular_demos.biomechanics_mjx import forward_kinematics as F  # noqa: E402
from monocular_demos.implicit_representation import ImplicitTrajectory, calculate_encoding_length  # noqa: E402

# ----- parameters: the authors' own (section 2.1.5 and 3.4.2), or the repo's where the paper says nothing (see the header)
FEATURES = (128, 256, 512, 1024)     # hidden layers of the MLP (paper)
RANK = 20                            # rank of the covariance (paper, section 3.4.2)
NP = 40                              # generalised coordinates: 6 pelvis, 34 joints with limits
SAMPLES, BATCH = 8, 100              # samples per time, time points per step (paper)
ITERS = 30000                        # optimisation steps (paper)
LR0, LR1, B1, WD = 1e-3, 1e-8, 0.8, 1e-5   # exponential decay, AdamW (paper)
PSI_LR, PSI_START = 1e-3, 7000       # separate Adam for the likelihood, psi frozen before (paper)
PSI_INIT = (2.0, 5.0, 5.0)           # px, initial choice
LIMIT_SLOPE = 1000.0                 # nats per radian outside the joint limits, initial choice
OFFSET_REG = 100.0                   # repo's site_offset_regularization
COV_SAMPLES = 250                    # samples for the covariance of the joints (paper, section 3.5.1)
MIN_FREQ = 80.0                      # Hz, encoding of time (paper)
SIGMA_FLOOR, INIT_SIGMA = 1e-3, 0.1  # floor of the sd, initial sd (rad, m) of the posterior
IK_STARTS = 4                        # starts of the inverse kinematics on the yaw of the pelvis
INIT_TICKS = 20                      # ticks triangulated for the initial pose of each segment

# COCO-17 -> the site of the model nearest to it at the neutral pose (approximate: the offsets are learned)
SITE = {'nose': 'Head', 'left_eye': 'lfronthead', 'right_eye': 'rfronthead', 'left_ear': 'lcheek', 'right_ear': 'rcheek',
        'left_shoulder': 'LShoulder', 'right_shoulder': 'RShoulder', 'left_elbow': 'LElbow', 'right_elbow': 'RElbow',
        'left_wrist': 'LWrist', 'right_wrist': 'RWrist', 'left_hip': 'LHip', 'right_hip': 'RHip', 'left_knee': 'LKnee',
        'right_knee': 'RKnee', 'left_ankle': 'LAnkle', 'right_ankle': 'RAnkle'}
NK = len(C.COCO)                     # 17 keypoints, in COCO order
assert [SITE[n] for n in C.JOINTS] == [SITE[n] for n in C.COCO[5:]]

# ----- the model (read from the repo): built once
FK = F.ForwardKinematics()           # humanoid_torque.xml
MJX = FK.mjx_model
assert MJX.nq == MJX.njnt == NP
MIX = jnp.asarray(FK.build_default_scale_mixer())              # bodies x 8 body scales
IDX = np.array([FK.raw_site_names.index(SITE[n]) for n in C.COCO])
LO, HI = np.asarray(MJX.jnt_range[:, 0]), np.asarray(MJX.jnt_range[:, 1])
LIM = np.asarray(MJX.jnt_limited).astype(bool)                 # False for the pelvis
MID, HALF = (LO + HI) / 2, np.maximum((HI - LO) / 2, 0.01)
AXES = np.asarray(MJX.jnt_axis)
ZJOINT = [j for j in (3, 4, 5) if abs(AXES[j, 2]) > 0.5][0]     # pelvis joint about the vertical axis (yaw)
D_OUT = NP + NP * RANK + NP                                    # mean, low-rank factor, diagonal (per time)


def model_for(bs, off):
    """The MJX model of a subject: 8 body scales (1 + mixer @ bs) and the offsets of the 17 keypoint sites."""
    mm = F.scale_model(MJX, 1 + MIX @ bs[:, None])
    return F.offset_sites(mm, jnp.zeros((MJX.nsite, 3)).at[IDX].set(off))


def keypoints(mm, Q):
    """Q (N, 40) -> the 17 keypoint sites (N, 17, 3), world metres, z up (the model is z up)."""
    d0 = mjx.make_data(mm)
    return jax.vmap(lambda q: mjx.kinematics(mm, d0.replace(qpos=q)).site_xpos[IDX])(Q)


def project(X, P):
    """X (..., 17, 3) world, P (C, 3, 4) -> pixels (..., C, 17, 2)."""
    Xh = jnp.concatenate([X, jnp.ones(X.shape[:-1] + (1,), X.dtype)], -1)
    x = jnp.einsum('cij,...kj->...cki', P, Xh)
    return x[..., :2] / x[..., 2:3]


def mean_of(raw):
    """The mean of the joints: the 34 limited ones through tanh rescaled to their limits, the pelvis as it is."""
    return jnp.where(LIM, MID + HALF * jnp.tanh(raw), raw)


def heads(out):
    """MLP output (..., D_OUT) -> mean (..., 40), low-rank factor U (..., 40, RANK), sd (..., 40)."""
    mu = mean_of(out[..., :NP])
    U = out[..., NP:NP + NP * RANK].reshape(out.shape[:-1] + (NP, RANK))
    sd = jax.nn.softplus(out[..., NP + NP * RANK:]) + SIGMA_FLOOR
    return mu, U, sd


def entropy(U, sd):
    """Entropy of N(mu, diag(sd^2) + U U^T): 0.5 (d (1 + log 2 pi) + log det), the determinant by the matrix determinant lemma."""
    inv = 1.0 / sd ** 2
    M = jnp.eye(RANK) + jnp.einsum('...ir,...i,...is->...rs', U, inv, U)
    logdet = jnp.sum(2 * jnp.log(sd), -1) + jnp.linalg.slogdet(M)[1]
    return 0.5 * (NP * (1 + jnp.log(2 * jnp.pi)) + logdet)


def sample_ticks(key, starts, lens):
    """BATCH evenly spaced ticks in every segment, with a random phase: (S, BATCH) global ticks."""
    phase = jax.random.uniform(key, starts.shape)
    loc = jnp.floor((jnp.arange(BATCH)[None] + phase[:, None]) * (lens[:, None] / BATCH)).astype(jnp.int32)
    return starts[:, None] + jnp.minimum(loc, lens[:, None] - 1)


def traj_out(trajs, times):
    """trajs: the MLPs of the segments (stacked), times (S, N) seconds -> (S, N, D_OUT)."""
    return jax.vmap(lambda tr, ts: jax.vmap(lambda t: tr(t)[:, 0])(ts))(trajs, times)


def neg_elbo(main, psi_raw, g, eps1, eps2, gate, Y, conf, valid, P, tsec, starts):
    """-mean over the time points of the ELBO (Eq. 1): entropy + expected keypoint log-likelihood + expected log prior.
    g (S, B) global ticks; eps1 (S, B, K, 40), eps2 (S, B, K, RANK) standard normals (reparameterisation)."""
    t_rel = tsec[g]                                             # (S, B) seconds from the start of the segment
    out = traj_out(main['mlp'], t_rel)
    mu, U, sd = heads(out)
    H = entropy(U, sd)                                          # (S, B)
    theta = mu[:, :, None] + sd[:, :, None] * eps1 + jnp.einsum('sbir,sbkr->sbki', U, eps2)
    S, B, K = theta.shape[:3]
    X = keypoints(model_for(main['shape'], main['off']), theta.reshape(-1, NP)).reshape(S, B, K, NK, 3)
    pts = project(X, P)                                         # (S, B, K, C, 17, 2)
    y, v = Y[g], valid[g]                                       # (S, B, C, 17, 2), (S, B, C, 17)
    psi = jax.nn.softplus(jnp.where(gate > 0, psi_raw, jax.lax.stop_gradient(psi_raw)))
    s = jnp.clip(1.0 - conf[g], 0.0, 1.0)                       # noise score: 1 - confidence
    width = psi[0] + psi[1] * s + psi[2] * s ** 2               # (S, B, C, 17) px
    err = jnp.sqrt(jnp.sum((pts - y[:, :, None]) ** 2, -1) + 1e-12)   # (S, B, K, C, 17)
    ll = jnp.where(v[:, :, None], -jnp.log(width)[:, :, None] - err / width[:, :, None], 0.0)
    ll = jnp.mean(jnp.sum(ll, (-1, -2)), -1)                    # (S, B): sum over cameras and keypoints, mean over samples
    lo, hi = jnp.asarray(LO), jnp.asarray(HI)
    viol = jnp.where(jnp.asarray(LIM), jnp.maximum(lo - theta, 0) + jnp.maximum(theta - hi, 0), 0.0)
    lp = jnp.mean(-LIMIT_SLOPE * jnp.sum(viol, -1), -1)         # (S, B)
    elbo = H + ll + lp
    loss = -jnp.mean(elbo) + OFFSET_REG * jnp.sum(main['off'] ** 2)
    px = jnp.sum(jnp.where(v[:, :, None], err, 0.0)) / jnp.maximum(jnp.sum(v) * SAMPLES, 1)   # mean error, px, of the samples
    aux = dict(H=jnp.mean(H), ll=jnp.mean(ll), lp=jnp.mean(lp), px=px, width=jnp.mean(width))
    return loss, aux


def triangulate(P, Y, ok):
    """DLT of the 17 keypoints from the cameras with ok (C, 17): (17, 3), NaN where fewer than two cameras."""
    X = np.full((NK, 3), np.nan)
    for j in range(NK):
        cams = np.flatnonzero(ok[:, j])
        if len(cams) < 2:
            continue
        A = np.concatenate([np.stack([Y[c, j, 0] * P[c, 2] - P[c, 0], Y[c, j, 1] * P[c, 2] - P[c, 1]]) for c in cams])
        x = np.linalg.svd(A)[2][-1]
        X[j] = x[:3] / x[3]
    return X


def choose_detections(scene, net, cams, T):
    """One detection per camera and tick. Seed: the detection with the highest person score of the camera. Where a camera
    has several detections, the one most consistent with the triangulation of the other cameras is kept (median
    reprojection error over the keypoints the others triangulate), the cameras are visited in turn, up to 3 rounds.
    Returns Y (T, C, 17, 2) px (NaN where not seen), conf (T, C, 17) in [0, 1], valid (T, C, 17), and the number of ticks
    where the choice was needed."""
    d = np.load(os.path.join(scene.root, '%s_2d.npz' % net))
    tick, cam, score, kp = d['tick'].astype(int), d['cam'].astype(int), d['score'].astype(float), d['kp'].astype(float)
    thr = C.SEEN.get(net.replace('-occ', ''), 0.5)
    P = scene.P
    per_tick = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(np.isin(cam, cams) & (tick < T)):
        per_tick[tick[i]][cam[i]].append(i)
    Y = np.full((T, len(cams), NK, 2), np.nan)
    conf = np.zeros((T, len(cams), NK))
    cidx = {c: k for k, c in enumerate(cams)}
    chosen = 0
    for t, cams_t in per_tick.items():
        pick = {c: max(rows, key=lambda i: (score[i], -i)) for c, rows in cams_t.items()}
        multi = [c for c, rows in cams_t.items() if len(rows) > 1]
        if multi:
            chosen += 1
            for _ in range(3):
                changed = False
                for c in multi:
                    new = consistent(c, cams_t[c], [cc for cc in pick if cc != c], pick, score, kp, P, thr)
                    changed |= new != pick[c]
                    pick[c] = new
                if not changed:
                    break
        for c, i in pick.items():
            ok = kp[i, :, 2] >= thr
            Y[t, cidx[c]] = np.where(ok[:, None], kp[i, :, :2], np.nan)
            conf[t, cidx[c]] = np.where(ok, np.clip(kp[i, :, 2], 0, 1), 0)
    return Y, conf, np.isfinite(Y[..., 0]), chosen


def consistent(c, rows, others, pick, score, kp, P, thr):
    """The row of camera c most consistent with the triangulation of the other cameras' picks; the highest score if the
    others do not allow it (fewer than two cameras, or no keypoint triangulated)."""
    seed = max(rows, key=lambda i: (score[i], -i))
    if len(others) < 2:
        return seed
    Yo = np.stack([kp[pick[cc], :, :2] for cc in others])
    oko = np.stack([kp[pick[cc], :, 2] >= thr for cc in others])
    X3 = triangulate(P[others], Yo, oko)
    tri = np.isfinite(X3).all(-1)
    best, best_err = seed, np.inf
    for i in rows:
        ok = (kp[i, :, 2] >= thr) & tri
        if not ok.any():
            continue
        x = np.concatenate([X3, np.ones((NK, 1))], 1) @ P[c].T
        e = np.linalg.norm(x[:, :2] / x[:, 2:3] - kp[i, :, :2], axis=-1)[ok]
        if np.median(e) < best_err:
            best, best_err = i, np.median(e)
    return best


_ZERO = model_for(jnp.zeros(8), jnp.zeros((NK, 3)))       # scale 1, no offsets: the model of the initial pose
_kp0 = jax.jit(lambda q: keypoints(_ZERO, q[None])[0])
_jac0 = jax.jit(jax.jacfwd(lambda q: keypoints(_ZERO, q[None])[0]))


def ik_init(X3):
    """Inverse kinematics on the 40 angles to the triangulated keypoints X3 (17, 3): four starts on the yaw of the pelvis,
    the best kept. Returns the angles and the rms of the residual (m)."""
    from scipy.optimize import least_squares
    ok = np.isfinite(X3).all(-1)
    Xo = np.where(ok[:, None], X3, 0.0)
    w = ok.astype(float)
    resid = jax.jit(lambda q: ((_kp0(q) - Xo) * w[:, None]).reshape(-1))
    jres = jax.jit(lambda q: (_jac0(q) * w[:, None, None]).reshape(-1, NP))
    lo_b, hi_b = np.where(LIM, LO, -np.inf), np.where(LIM, HI, np.inf)
    best = None
    for yaw in np.linspace(0, 2 * np.pi, IK_STARTS, endpoint=False):
        q = np.zeros(NP)
        q[ZJOINT] = yaw
        # the three slides of the pelvis move the whole body: set them so that the centroid meets the triangulated one
        c0 = np.asarray(_kp0(jnp.asarray(q)))[ok].mean(0)
        q[:3] = np.linalg.solve(AXES[:3].T, Xo[ok].mean(0) - c0)
        q = np.clip(q, lo_b + 1e-3, hi_b - 1e-3)
        r = least_squares(lambda x: np.asarray(resid(jnp.asarray(x))), q, jac=lambda x: np.asarray(jres(jnp.asarray(x))),
                          bounds=(lo_b, hi_b), max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(np.sqrt(2 * best.cost / max(1, ok.sum() * 3)))


def init_pose(P, Y, valid, s0, s1):
    """Initial pose of a segment from the triangulation of up to INIT_TICKS of its ticks (no ground truth)."""
    good = [t for t in range(s0, s1) if valid[t].sum() >= 12]
    if not good:
        return np.zeros(NP), np.nan
    pick = np.array(good)[np.linspace(0, len(good) - 1, min(INIT_TICKS, len(good))).astype(int)]
    X3 = np.nanmedian(np.stack([triangulate(P, Y[t], valid[t]) for t in pick]), 0)
    return ik_init(X3)


def inv_mean(q):
    """The raw MLP output for a mean q (inverse of mean_of)."""
    raw = q.copy()
    raw[LIM] = np.arctanh(np.clip((q[LIM] - MID[LIM]) / HALF[LIM], -0.98, 0.98))
    return raw


def build(key, S, q_init, L, max_time):
    keys = jax.random.split(key, S)
    trajs = []
    for s in range(S):
        bias = np.zeros(D_OUT, np.float32)
        bias[:NP] = inv_mean(q_init[s])
        bias[NP + NP * RANK:] = np.log(np.expm1(INIT_SIGMA))
        trajs.append(ImplicitTrajectory(features=list(FEATURES), joints=D_OUT, spatial_dims=1, encoding_length=L,
                                        max_time=max_time, custom_bias=bias, key=keys[s]))
    stacked = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *trajs)
    stacked = eqx.tree_at(lambda m: m.final.weight, stacked, jnp.zeros_like(stacked.final.weight))
    return stacked


def fit(scene, net, cams, T, args, log):
    P = scene.P[cams].astype(np.float32)
    Y, conf, valid, chosen = choose_detections(scene, net, cams, T)
    t_ms = np.asarray(scene.t[:T], float)
    seg = np.asarray(scene.segment[:T])
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    ends = np.r_[starts[1:], T]
    S = len(starts)
    lens = ends - starts
    tsec = np.zeros(T)
    for a, b in zip(starts, ends):
        tsec[a:b] = (t_ms[a:b] - t_ms[a]) / 1000.0
    max_time = float(np.ceil(lens.max() * np.median(np.diff(t_ms)) / 1000)) + 1.0   # s, as the repo: one second more
    L = calculate_encoding_length(max_time, min_freq=args.min_freq)
    log('detections: %d ticks with a person in >= 1 camera, %d ticks with a choice between detections, %d cameras, %d segments, max_time %.1f s, encoding %d' % (
        int(valid.any((1, 2)).sum()), chosen, len(cams), S, max_time, L))
    q_init, rms = [], []
    for a, b in zip(starts, ends):
        q, r = init_pose(P, Y, valid, a, b)
        q_init.append(q)
        rms.append(r)
    q_init = np.stack(q_init)
    log('initial pose (IK on triangulated points, rms mm per segment): %s' % ' '.join('%.0f' % (1000 * r) for r in rms))

    key = jax.random.PRNGKey(0)
    main = {'mlp': build(key, S, q_init, L, max_time), 'shape': jnp.zeros(8), 'off': jnp.zeros((NK, 3))}
    psi_raw = jnp.log(jnp.expm1(jnp.asarray(PSI_INIT, jnp.float32)))
    sched = optax.exponential_decay(LR0, transition_steps=1, decay_rate=(LR1 / LR0) ** (1.0 / args.steps), end_value=LR1)
    # weight decay on every parameter but the length of time of the MLP (a constant of the model, the repo's max_time)
    wd_mask = jax.tree_util.tree_map_with_path(lambda path, _: 'max_time' not in jax.tree_util.keystr(path), main)
    opt = optax.adamw(sched, b1=B1, weight_decay=WD, mask=wd_mask)
    opt_psi = optax.adam(PSI_LR)
    st, st_psi = opt.init(main), opt_psi.init(psi_raw)
    Yj, confj, validj = jnp.asarray(np.nan_to_num(Y)), jnp.asarray(conf), jnp.asarray(valid)
    Pj, tsecj = jnp.asarray(P), jnp.asarray(tsec, jnp.float32)
    sj, lj = jnp.asarray(starts, jnp.int32), jnp.asarray(lens, jnp.int32)

    @jax.jit
    def step(main, st, psi_raw, st_psi, key, i):
        k1, k2, k3 = jax.random.split(key, 3)
        g = sample_ticks(k1, sj, lj)
        eps1 = jax.random.normal(k2, (S, BATCH, SAMPLES, NP))
        eps2 = jax.random.normal(k3, (S, BATCH, SAMPLES, RANK))
        gate = (i >= PSI_START).astype(jnp.float32)
        (loss, aux), (gm, gp) = jax.value_and_grad(neg_elbo, argnums=(0, 1), has_aux=True)(
            main, psi_raw, g, eps1, eps2, gate, Yj, confj, validj, Pj, tsecj, sj)
        um, st = opt.update(gm, st, main)
        main = optax.apply_updates(main, um)
        up, st_psi = opt_psi.update(gp, st_psi)
        return main, st, psi_raw + up, st_psi, loss, aux

    t0 = time.perf_counter()
    for i in range(args.steps):
        key, sub = jax.random.split(key)
        main, st, psi_raw, st_psi, loss, aux = step(main, st, psi_raw, st_psi, sub, jnp.asarray(i))
        if i % args.log_every == 0 or i == args.steps - 1:
            a = jax.device_get(aux)
            log('step %6d  elbo %9.2f  H %7.2f  ll %9.2f  prior %9.2f  px %6.2f  width %5.2f  psi %s  %.0fs' % (
                i, -float(loss), a['H'], a['ll'], a['lp'], a['px'], a['width'],
                np.round(np.asarray(jax.nn.softplus(psi_raw)), 2).tolist(), time.perf_counter() - t0))
    return main, starts, ends, Y, valid, tsec, P


def posterior(main, starts, ends, tsec, T, P, Y, valid, seed=1):
    """Per tick: the mean (the predicted keypoints, 12 joints of common.JOINTS), the covariance of the joints by sampling
    and the reprojection error of the mean (px, median of the detections used)."""
    S = len(starts)
    Tmax = int((ends - starts).max())
    idx = np.zeros((S, Tmax), int)                               # padded with the last tick of the segment
    for s, (a, b) in enumerate(zip(starts, ends)):
        idx[s, :b - a] = np.arange(a, b)
        idx[s, b - a:] = b - 1
    times = jnp.asarray(np.take(np.asarray(tsec, np.float32), idx))
    mu, U, sd = jax.jit(heads)(jax.jit(traj_out)(main['mlp'], times))     # (S, Tmax, 40), (.., 40, R), (.., 40)
    mm = jax.jit(model_for)(main['shape'], main['off'])
    kp_mean = jax.jit(lambda q: keypoints(mm, q))(mu.reshape(-1, NP)).reshape(S, Tmax, NK, 3)
    pose = np.asarray(kp_mean[..., 5:, :]).reshape(S * Tmax, 12, 3)
    ncov = len(pose)
    key = jax.random.PRNGKey(seed)
    CH = 64                                                      # ticks per chunk: bounded memory on the shared GPU
    flat = [jnp.pad(x, ((0, (-ncov) % CH),) + ((0, 0),) * (x.ndim - 1))
            for x in (mu.reshape(-1, NP), U.reshape(-1, NP, RANK), sd.reshape(-1, NP))]

    @jax.jit
    def cov_chunk(k, m, u, s_):
        e1 = jax.random.normal(k, (CH, COV_SAMPLES, NP))                    # the noise of this chunk only
        e2 = jax.random.normal(jax.random.fold_in(k, 1), (CH, COV_SAMPLES, RANK))
        th = m[:, None] + s_[:, None] * e1 + jnp.einsum('cir,ckr->cki', u, e2)     # (c, K, 40): samples of the angles
        X = keypoints(mm, th.reshape(-1, NP)).reshape(CH, COV_SAMPLES, NK, 3)[:, :, 5:]
        d = X - X.mean(1, keepdims=True)
        return jnp.einsum('ckja,ckjb->cjab', d, d) / (COV_SAMPLES - 1)

    covs = [np.asarray(cov_chunk(jax.random.fold_in(key, i), *[x[a:a + CH] for x in flat]))
            for i, a in enumerate(range(0, ncov, CH))]
    cov = np.concatenate(covs)[:ncov].reshape(S, Tmax, 12, 3, 3)
    # back to the ticks of the scene
    pose_t, cov_t = np.full((T, 12, 3), np.nan), np.full((T, 12, 3, 3), np.nan)
    for s, (a, b) in enumerate(zip(starts, ends)):
        pose_t[a:b] = pose.reshape(S, Tmax, 12, 3)[s, :b - a]
        cov_t[a:b] = cov[s, :b - a]
    # reprojection of the mean on the detections used (px)
    X17 = np.asarray(kp_mean).reshape(S * Tmax, NK, 3)
    reproj = np.full(T, np.nan)
    for s, (a, b) in enumerate(zip(starts, ends)):
        X = np.asarray(kp_mean[s, :b - a])
        proj = np.asarray(project(jnp.asarray(X), jnp.asarray(P)))              # (ticks, C, 17, 2)
        e = np.linalg.norm(proj - np.nan_to_num(Y[a:b], nan=1e9), axis=-1)
        e = np.where(valid[a:b], e, np.nan)
        reproj[a:b] = np.nanmedian(e.reshape(b - a, -1), axis=1) if np.isfinite(e).any() else np.nan
    return pose_t, cov_t, reproj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('scene')
    ap.add_argument('--net', required=True)
    ap.add_argument('--kind', default='2d', choices=['2d', '3d'])
    ap.add_argument('--cameras', default='all')
    ap.add_argument('--steps', type=int, default=ITERS)
    ap.add_argument('--min-freq', type=float, default=MIN_FREQ)
    ap.add_argument('--max-ticks', type=int, default=None)
    ap.add_argument('--label', default='cotton')
    ap.add_argument('--log-every', type=int, default=1000)
    ap.add_argument('--missing', action='store_true', help='skip the results that exist')
    a = ap.parse_args()
    if a.kind != '2d':
        sys.exit('cotton: not applicable to --kind %s, the posterior is fitted to the 2D detections (use --kind 2d)' % a.kind)
    scene = C.Scene(a.scene)
    cams = scene.camera_subset(a.cameras)
    T = len(scene) if a.max_ticks is None else min(a.max_ticks, len(scene))
    label = a.label if a.max_ticks is None else '%s_t%d' % (a.label, a.max_ticks)
    path = C.result_path(a.scene, label, a.net, a.kind, a.cameras)
    if a.missing and os.path.exists(path) and os.path.exists(path[:-4] + '.cov.npz'):
        print('cotton %s %s: exists, skipped' % (a.scene, a.net))
        return
    log = lambda m: print('[cotton %s %s %s] %s' % (a.scene, a.net, a.cameras, m), flush=True)  # noqa: E731
    t0 = time.perf_counter()
    main_p, starts, ends, Y, valid, tsec, P = fit(scene, a.net, cams, T, a, log)
    pose, cov, reproj = posterior(main_p, starts, ends, tsec, T, P, Y, valid)
    seconds = time.perf_counter() - t0
    frames = [[(0, pose[t])] for t in range(T)]
    C.save_result(a.scene, label, a.net, a.kind, a.cameras, frames, seconds)
    tmp = path[:-4] + '.cov.%d.tmp.npz' % os.getpid()
    np.savez_compressed(tmp, tick=np.arange(T, dtype=np.int32), id=np.zeros(T, np.int64), cov=cov.astype(np.float32))
    os.replace(tmp, path[:-4] + '.cov.npz')
    log('reprojection of the mean: median %.1f px over the ticks' % np.nanmedian(reproj))
    print('cotton %s %s %s cameras=%s ticks=%d time=%.1f s (%.2f ms/tick) -> %s' % (
        a.scene, a.net, a.kind, a.cameras, T, seconds, 1000 * seconds / max(T, 1), path), flush=True)


if __name__ == '__main__':
    main()
