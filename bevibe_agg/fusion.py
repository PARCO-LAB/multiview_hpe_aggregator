"""Multi-view fusion of the detections of one person: V views of (18, 3) points with confidence -> one (18, 3) skeleton.

Methods (`FusionParams.method`):
- `median`: per-joint, per-axis median of the views (like the 2023 aggregator);
- `mean`: per-joint mean;
- `wmean`: mean weighted by confidence ** `conf_power`;
- `robust`: weighted mean with iteratively reweighted (Huber) residuals, views farther than `reject` from the others
  dropped;
- `ray`: RGB-D noise model. A depth camera measures the direction of a point well and its depth badly, so each view
  is a Gaussian elongated along the camera ray (lateral sigma `lat * depth`, depth sigma `dep0 + dep2 * depth^2`),
  scaled by confidence; views are combined by information-weighted least squares, with Huber reweighting on the
  Mahalanobis residual. Needs the camera centres (from <topic>/meta); without any it falls back to `robust`, and a
  view whose camera centre is unknown gets isotropic noise.
"""
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .joints import N_JOINTS, fill_midpoints


@dataclass
class FusionParams:
    method: str = 'ray'
    conf_power: float = 1.0
    huber: float = 0.05        # m (robust), or Mahalanobis units x 0.01 (ray: huber / 0.01 sigmas)
    reject: float = 0.25       # m, views farther than this from the robust centre are dropped (if >= 2 views agree)
    iters: int = 3
    lat: float = 0.01          # ray: lateral sigma per metre of depth
    dep0: float = 0.02         # ray: depth sigma at 0 m
    dep2: float = 0.005        # ray: depth sigma growth per m^2
    min_views: int = 1         # joints seen by fewer views are left out


def fuse(xyz: np.ndarray, conf: np.ndarray, centers: Optional[List[Optional[np.ndarray]]],
         p: FusionParams, midpoints: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """xyz (V, J, 3) with NaN, conf (V, J). Returns the fused (J, 3) (NaN where unknown) and the views per joint.
    `midpoints`: J is the 18-joint layout, recompute mid_shoulders/mid_hips from the fused pairs."""
    valid = (conf > 0) & np.all(np.isfinite(xyz), axis=2)
    n = valid.sum(axis=0)
    x = np.where(valid[..., None], xyz, 0.0)
    w = np.where(valid, np.maximum(conf, 1e-3) ** p.conf_power, 0.0)
    if p.method == 'median':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            m = np.nanmedian(np.where(valid[..., None], xyz, np.nan), axis=0)
    elif p.method == 'mean':
        m = _wmean(x, valid.astype(float))
    elif p.method == 'wmean':
        m = _wmean(x, w)
    elif p.method == 'robust':
        m = _robust(x, w, p)
    elif p.method == 'ray' and centers is None:
        m = _robust(x, w, p)           # no camera positions (no <topic>/meta): the robust mean is better
    elif p.method == 'ray':
        m = _ray(x, w, centers, p)
    else:
        raise ValueError('unknown fusion method %r' % p.method)
    out = np.where((n >= max(1, p.min_views))[:, None], m, np.nan)
    if midpoints:  # they stay consistent with their pair
        c = np.where(np.all(np.isfinite(out), axis=1), 1.0, 0.0)
        fill_midpoints(out, c)
    return out, n


def _wmean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    s = w.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(s[:, None] > 0, (w[..., None] * x).sum(0) / s[:, None], np.nan)


def _wmedian(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per joint and axis weighted median of (V, J, 3) with weights (V, J) (0 = absent)."""
    big = np.where(w[..., None] > 0, x, np.inf)
    o = np.argsort(big, axis=0)
    xs = np.take_along_axis(big, o, axis=0)
    ws = np.take_along_axis(np.broadcast_to(w[..., None], x.shape), o, axis=0)
    cw = np.cumsum(ws, axis=0)
    half = cw[-1:] / 2
    k = np.argmax(cw >= half, axis=0)                     # first index reaching half of the weight
    m = np.take_along_axis(xs, k[None], axis=0)[0]
    return np.where(cw[-1] > 0, m, np.nan)


def _reject(x: np.ndarray, m: np.ndarray, w: np.ndarray, reject: float) -> np.ndarray:
    r = np.linalg.norm(x - np.nan_to_num(m)[None], axis=2)
    keep = (r <= reject) & (w > 0)
    nk, nv = keep.sum(0), (w > 0).sum(0)
    apply = (nk >= 2) | ((nk == 1) & (nv == 2))
    return np.where(apply[None] & ~keep, 0.0, w)


def _robust(x: np.ndarray, w: np.ndarray, p: FusionParams) -> np.ndarray:
    m = _wmedian(x, w)
    w = _reject(x, m, w, p.reject)
    for _ in range(p.iters):
        r = np.linalg.norm(x - np.nan_to_num(m)[None], axis=2)
        h = np.where(r <= p.huber, 1.0, p.huber / np.maximum(r, 1e-9))
        m = _wmean(x, w * h)
    return m


def _info(x: np.ndarray, centers, p: FusionParams) -> np.ndarray:
    """Information matrices (V, J, 3, 3) of the views."""
    V, J, _ = x.shape
    iso = np.eye(3) / (p.dep0 + p.dep2 * 9.0) ** 2
    A = np.broadcast_to(iso, (V, J, 3, 3)).copy()
    if centers is None:
        return A
    for v, c in enumerate(centers):
        if c is None:
            continue
        d = x[v] - c[None]
        depth = np.maximum(np.linalg.norm(d, axis=1), 0.3)
        u = d / depth[:, None]
        uu = u[:, :, None] * u[:, None, :]
        s_lat = np.maximum(p.lat * depth, 1e-3)
        s_dep = p.dep0 + p.dep2 * depth ** 2
        A[v] = (np.eye(3)[None] - uu) / s_lat[:, None, None] ** 2 + uu / s_dep[:, None, None] ** 2
    return A


def _ray(x: np.ndarray, w: np.ndarray, centers, p: FusionParams) -> np.ndarray:
    A = _info(x, centers, p)
    m = _wmedian(x, w)
    w = _reject(x, m, w, p.reject)
    k = p.huber / 0.01  # Huber threshold in sigmas
    h = np.ones_like(w)
    eye = np.eye(3)[None] * 1e-9
    for _ in range(p.iters + 1):
        ww = (w * h)[..., None, None]
        H = (ww * A).sum(0) + eye                               # (J, 3, 3)
        b = (ww * A @ x[..., None]).sum(0)                       # (J, 3, 1)
        m = np.linalg.solve(H, b)[..., 0]
        r = x - m[None]
        maha = np.sqrt(np.maximum(np.einsum('vji,vjik,vjk->vj', r, A, r), 0.0))
        h = np.where(maha <= k, 1.0, k / np.maximum(maha, 1e-9))
    return np.where((w.sum(0) > 0)[:, None], m, np.nan)


def views(dets, centers: Dict[str, Optional[np.ndarray]], extra: bool = False):
    """Stacks detections for fuse() (their joints.EXTRA keypoints if `extra`; None if no detection has them)."""
    if extra:
        dets = [d for d in dets if d.ext_xyz is not None]
        if not dets:
            return None, None, None
        xyz = np.stack([d.ext_xyz for d in dets])
        conf = np.stack([d.ext_conf for d in dets])
    else:
        xyz = np.stack([d.xyz for d in dets])
        conf = np.stack([d.conf for d in dets])
    c = [centers.get(d.cam) for d in dets]
    return xyz, conf, (None if all(v is None for v in c) else c)
