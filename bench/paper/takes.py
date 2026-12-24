"""Take by take comparison on the scenes with one person: python bench/paper/takes.py <scenes> <net,net> <cameras> <method> <method> ...

For every other method: takes in which the first one is better, mean difference with its 95% interval (bootstrap over the takes) and
the Wilcoxon signed-rank p. Error of a take: mean over its joints, in the ticks where both methods give the joint.
"""
import sys

import numpy as np
from scipy.stats import wilcoxon

import common as C


def errors(scene, G, path):
    """T x 12 (m), of the estimated person closest to the annotated one; NaN where there is none within 0.5 m"""
    d, E = np.load(path), np.full((len(G), 12), np.nan)
    e = np.linalg.norm(d['pose'] - G[d['tick']], axis=-1)
    m = np.where(np.isfinite(e).sum(1) >= 3, np.nanmean(np.where(np.isfinite(e), e, np.nan), axis=1), np.inf)
    for i in np.argsort(-m):                                    # the closest is written last
        if m[i] < 0.5:
            E[d['tick'][i]] = e[i]
    return E


def main():
    scenes, nets, cameras, methods = sys.argv[1].split(','), sys.argv[2].split(','), sys.argv[3], sys.argv[4:]
    rng, D = np.random.RandomState(0), {m: [] for m in methods[1:]}
    for s in scenes:
        scene = C.Scene(s)
        G = scene.gt()[:, 0]
        for n in nets:
            E = {m: errors(scene, G, C.result_path(s, m, n, '2d', cameras)) for m in methods}
            for m in methods[1:]:
                both = np.isfinite(E[m]) & np.isfinite(E[methods[0]])
                for k in range(scene.segment.max() + 1):
                    b = both & (scene.segment == k)[:, None]
                    if b.sum() > 100:
                        D[m].append(1000 * (E[methods[0]][b].mean() - E[m][b].mean()))
    for m, d in D.items():
        d = np.array(d)
        boot = np.mean(d[rng.randint(len(d), size=(5000, len(d)))], axis=1)
        print('%s - %-10s %+6.1f mm [%+.1f, %+.1f]  better in %d of %d takes  p = %.1g' % (
            methods[0], m, d.mean(), *np.percentile(boot, [2.5, 97.5]), (d < 0).sum(), len(d), wilcoxon(d).pvalue))


if __name__ == '__main__':
    import warnings
    warnings.simplefilter('ignore')
    main()
