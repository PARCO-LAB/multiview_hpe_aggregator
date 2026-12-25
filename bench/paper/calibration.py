"""How much the covariance that a method gives for each joint can be trusted, and whether it is worth having.

    .venv/bin/python bench/paper/calibration.py cross                     # dev scenes, each one with the fit of the others
    .venv/bin/python bench/paper/calibration.py fit                       # on the dev scenes only -> calibration.json
    .venv/bin/python bench/paper/calibration.py test <group> ...          # see GROUPS

--method cotton or kwon: methods that give a covariance too. Without a fit only their own covariance is measured (raw).
--on <group>: fit on that group instead, and test with that fit. With h36m_two every method is calibrated on the same people
(S9 and S11), for a comparison on equal terms on the others.

The error of a joint also has a part that no covariance of the pose tells (network and ground truth do not call the same
point "shoulder"). Hence C = scale[v] S + common^2 I, with S the covariance of the method and v the cameras that the method used
for that joint in that tick (0, 1, 2, 3 or more): five numbers for each kind of input, by maximum likelihood on dev. The
likelihood is a Student t (degrees of freedom fitted too): errors have long tails.

Terms of comparison, fitted in the same way on the same data:
- single: as above with the same scale for every v;
- constant: the same isotropic covariance for every joint;
- views: one isotropic covariance for each v. It knows how many images the joint is in, but not the pose.

Printed for each of them:
- coverage of the regions that should hold 50, 90 and 95% of the errors;
- nll: mean negative log-likelihood (lower: more informative);
- margin: a robot must stay as far as the joint may be. Distance along a random horizontal direction, one-sided 99% bound: how
  often it is exceeded (should be 1%), and how large it is on average (cm, smaller: the robot stops less);
- equal: the same margin once each bound is rescaled on the test data to be exceeded exactly 1% of the times, so that the sizes
  compare at the same safety. Uses the ground truth of the test: it is a measure, not a result one could have in advance.
"""
import argparse
import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from visibility import views  # noqa: E402

ROOT_SPEED = 1.5            # m/s, MAP_ROOT_SPEED of COMETH: what the position of a person nobody sees may do
F, A, B = 'k6+k7+k8+k9+k10', 'c54138969', 'c55011271'
PAN = ['panoptic_' + s for s in ('office1', 'office2', 'haggling', 'ultimatum')]
GROUPS = {              # scenes, networks, kinds, cameras
    'dev': (['dev_haggling', 'dev_sports', 'dev_build', 'dev_ultimatum'], ['yolo26s', 'vitpose'], ['2d', '3d'], ['all', 'k6+k8+k10', 'k6+k10']),
    'tools': (['panoptic_tools'], ['yolo26x', 'vitpose'], ['2d', '3d'], ['all', 'k1+k3+k5', 'k1+k5']),
    'h36m_new': (['h36m_s6', 'h36m_s8'], ['yolo26x', 'vitpose'], ['2d'], ['all', A + '+' + B]),
    'h36m_more': (['h36m_s1', 'h36m_s5', 'h36m_s7'], ['yolo26x', 'vitpose'], ['2d'], ['all', A + '+' + B]),
    'panoptic': (PAN, ['vitpose'], ['2d', '3d'], [F, 'k6+k10']),
    'hidden': (PAN, ['vitpose-occ'], ['2d', '3d'], [F, 'k6+k10']),
    'h36m_five': (['h36m_s%d' % i for i in (1, 5, 6, 7, 8)], ['vitpose'], ['2d'], ['all', A + '+' + B]),
    'dev_one': (['dev_haggling', 'dev_sports', 'dev_build', 'dev_ultimatum'], ['yolo26s', 'vitpose'], ['2d'], ['k6', 'k8', 'k10']),     # one camera
    'panoptic_one': (PAN, ['vitpose'], ['2d'], ['k6', 'k8', 'k10']),
    'h36m_one': (['h36m_s9', 'h36m_s11'], ['vitpose'], ['2d'], ['c54138969', 'c55011271', 'c58860488', 'c60457274']),
    'h36m_two': (['h36m_s9', 'h36m_s11'], ['vitpose'], ['2d'], ['all', A + '+' + B]),
    'single': (PAN[:2] + ['h36m_s6', 'h36m_s8'], ['vitpose'], ['2d'], [F + ',' + 'all', 'k6+k10,' + A + '+' + B]),    # one person
}
CLASSES = ['person not detected', 'none', 'one', 'two', 'three or more']
CACHE = os.path.expanduser('~/.cache/paper/pairs')
OUT = os.path.join(C.HERE, 'calibration.json')


def pairs(job):
    """
    Of the joints of the people found (at most 0.5 m away, as in common.score): errors (N x 3), covariances (N x 3 x 3), cameras
    that the method used (N) and cameras that really see the joint (N, by the ground truth; -1 if no camera detects the person at all)
    """
    from scipy.optimize import linear_sum_assignment
    name, method, net, kind, cameras = job
    path = C.result_path(name, method, net, kind, cameras)
    if not os.path.exists(path[:-4] + '.cov.npz'):
        return None
    kept = os.path.join(CACHE, '%s__%s_%d.npz' % (name, os.path.basename(path)[:-4], os.path.getmtime(path[:-4] + '.cov.npz')))
    if os.path.exists(kept):
        d = np.load(kept)
        return tuple(d[k] for k in ('e', 'S', 'n', 'true'))
    scene = C.Scene(name)
    G, d, u = scene.gt(), dict(np.load(path)), dict(np.load(path[:-4] + '.cov.npz'))
    cov, pose = u['cov'].astype(float), d['pose'].astype(float)
    if 'age' in u:
        cov = cov + (ROOT_SPEED * u['age'].astype(float))[:, None, None, None]**2 * np.eye(3)
    seen = views(scene, G, net, cameras)
    seen[~seen.any(-1)] = -1
    used = u.get('views')
    first = np.searchsorted(d['tick'], np.arange(len(G) + 1))
    e, S, n, true = [], [], [], []
    for t in range(len(G)):
        i = np.arange(first[t], first[t + 1])
        if not len(i):
            continue
        with np.errstate(all='ignore'):
            D = np.linalg.norm(G[t][:, None] - pose[i][None], axis=-1)
            W = np.where(np.isfinite(D).sum(-1) >= 3, np.nanmean(np.where(np.isfinite(D), D, np.nan), -1), 9.)
        for a, b in zip(*linear_sum_assignment(np.minimum(np.nan_to_num(W, nan=9.), 1))):
            if W[a, b] < 0.5:
                x = pose[i[b]] - G[t, a]
                ok = np.isfinite(x).all(-1) & np.isfinite(cov[i[b]]).all((-1, -2))
                e.append(x[ok]), S.append(cov[i[b]][ok]), true.append(seen[t, a][ok])
                n.append(np.maximum(seen[t, a], 0)[ok] if used is None else used[i[b]][ok])
    out = tuple(map(np.concatenate, (e, S, n, true)))
    os.makedirs(CACHE, exist_ok=True)
    np.savez(kept, **dict(zip(('e', 'S', 'n', 'true'), out)))
    return out


def load(group, method, kind, cameras=None, scenes=None, processes=4):
    every, nets, _, sets = GROUPS[group]
    jobs = [(s, method, n, kind, c) for s in scenes or every for n in nets for x in ([cameras] if cameras else sets) for c in x.split(',')
            if ',' not in x or ('k' in c) == s.startswith('panoptic')]
    with Pool(processes) as p:
        return [x for x in p.map(pairs, jobs) if x]


def covariances(model, par, S, n):
    if model == 'raw':
        return S
    if model in ('single', 'calibrated'):
        return np.array(par['scale'])[np.minimum(n, 3)][:, None, None] * S + par['common']**2 * np.eye(3)
    sd = np.full(len(S), par['sd']) if model == 'constant' else np.array(par['sd'])[np.minimum(n, 3)]
    return sd[:, None, None]**2 * np.eye(3)


def loglik(e, S, dof):
    """Multivariate Student t whose scale matrix is S (dof None: Gaussian)"""
    m = np.einsum('ni,ni->n', e, np.linalg.solve(S, e[:, :, None])[:, :, 0])
    half = np.linalg.slogdet(S)[1] / 2
    if dof is None:
        return -m / 2 - half - 1.5 * np.log(2 * np.pi)
    return special.gammaln((dof + 3) / 2) - special.gammaln(dof / 2) - 1.5 * np.log(dof * np.pi) - half - (dof + 3) / 2 * np.log1p(m / dof)


def fit(data):
    """Each recording weighs the same. -> {model: parameters}"""
    rng, e, S, n = np.random.default_rng(0), [], [], []
    for x in data:
        k = rng.integers(0, len(x[0]), 6000)
        e.append(x[0][k]), S.append(x[1][k]), n.append(x[2][k])
    e, S, n = map(np.concatenate, (e, S, n))
    out = {}
    unpack = {'single': lambda p: dict(scale=[np.exp(p[0])] * 4, common=np.exp(p[1]), dof=np.exp(p[-1]) + 1),
              'calibrated': lambda p: dict(scale=np.exp(p[:4]).tolist(), common=np.exp(p[4]), dof=np.exp(p[-1]) + 1),
              'constant': lambda p: dict(sd=np.exp(p[0]), dof=np.exp(p[-1]) + 1),
              'views': lambda p: dict(sd=np.exp(p[:4]).tolist(), dof=np.exp(p[-1]) + 1)}
    start = {'single': [0, -3.5, 1], 'calibrated': [0, 0, 0, 0, -3.5, 1], 'constant': [-3, 1], 'views': [-2, -2.5, -3, -3, 1]}
    for m, f in unpack.items():
        def cost(p):
            q = f(np.clip(p, -7, 7))
            return -loglik(e, covariances(m, q, S, n), q['dof']).mean() + 1e-4 * np.square(p).sum()     # keeps what the data do not tell
        r = optimize.minimize(cost, start[m], method='L-BFGS-B')
        out[m] = {k: (float(v) if np.ndim(v) == 0 else v) for k, v in f(r.x).items()}
    return out


def measure(model, par, e, S, n, rng):
    par = par.get(model, {})
    dof, Z = par.get('dof'), covariances(model, par, S, n)
    m = np.einsum('ni,ni->n', e, np.linalg.solve(Z, e[:, :, None])[:, :, 0])
    inside = stats.chi2(3).cdf(m) if dof is None else stats.f(3, dof).cdf(m / 3)
    a = rng.uniform(0, 2 * np.pi, len(e))
    u = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
    sd = np.sqrt(np.einsum('ni,nij,nj->n', u, Z, u))
    off, k = (e * u).sum(1), stats.norm.ppf(.99) if dof is None else stats.t(dof).ppf(.99)
    return dict(c50=100 * (inside <= .5).mean(), c90=100 * (inside <= .9).mean(), c95=100 * (inside <= .95).mean(),
                nll=-loglik(e, Z, dof).mean(), exceeded=100 * (off > k * sd).mean(), margin=100 * k * sd.mean(),
                equal=100 * np.quantile(off / sd, .99) * sd.mean())


def report(title, par, data):
    e, S, n = (np.concatenate([d[i] for d in data]) for i in range(3))
    true = np.minimum(np.concatenate([d[3] for d in data]), 3)
    size = np.linalg.norm(e, axis=1)
    rank = stats.spearmanr(np.sqrt(np.trace(S, axis1=1, axis2=2)), size)[0]
    print('\n%s: %d joints, mean error %.1f cm, rank correlation of the predicted and actual error %.2f' % (title, len(e), 100 * size.mean(), rank))
    print('| | inside 50% | 90% | 95% | nll | exceeded (1%) | margin (cm) | equal (cm) |\n|---|---|---|---|---|---|---|---|')
    for m in ['raw'] + list(par):
        r = measure(m, par, e, S, n, np.random.default_rng(1))
        print('| %s | %.0f | %.0f | %.0f | %.2f | %.1f | %.1f | %.1f |' % (m, r['c50'], r['c90'], r['c95'], r['nll'], r['exceeded'], r['margin'], r['equal']))
    for m in ('raw', 'calibrated', 'views') if par else ('raw',):
        z = [(c, true == i - 1) for i, c in enumerate(CLASSES)]
        print('  90% region, ' + m + ', by cameras that really see the joint: ' + ', '.join('%s %.0f%% (%d)' % (
            c, measure(m, par, e[k], S[k], n[k], np.random.default_rng(1))['c90'], k.sum()) for c, k in z if k.sum() > 200))


def main():
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['cross', 'fit', 'test'])
    ap.add_argument('groups', nargs='*')
    ap.add_argument('--method', default='mapik2')
    ap.add_argument('--on', default='dev', choices=list(GROUPS))
    a = ap.parse_args()
    key = a.method + ('' if a.on == 'dev' else '@' + a.on)
    par = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if a.command == 'cross':
        for k in ('2d', '3d'):
            data = {s: load('dev', a.method, k, scenes=[s]) for s in GROUPS['dev'][0]}
            data = {s: d for s, d in data.items() if d}
            for s in data:
                report('**%s, %s**' % (s, k.upper()), fit([x for q in data if q != s for x in data[q]]), data[s])
        return
    if a.command == 'fit':
        par[key] = {k: fit(load(a.on, a.method, k)) for k in GROUPS[a.on][2]}
        json.dump(par, open(OUT, 'w'), indent=1)
        print(json.dumps(par[key], indent=1))
    for g in a.groups or [a.on]:
        for k in GROUPS[g][2]:
            for c in GROUPS[g][3]:
                data = load(g, a.method, k, c)
                if data:
                    report('**%s, %s, %s, %s**' % (a.method, g, k.upper(), c), par.get(key, {}).get(k, {}), data)


if __name__ == '__main__':
    main()
