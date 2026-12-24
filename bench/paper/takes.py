"""Take by take comparison on the scenes with one person: python bench/paper/takes.py <scenes> <net,net> <cameras> <method> <method> ...

For every other method: takes in which the first one is better, mean difference with its 95% interval (bootstrap over the takes) and
the Wilcoxon signed-rank p, and the mean difference in each scene (a subject of Human3.6M). Error of a take: mean over its joints, in
the ticks where both methods give the joint, then over the networks.
"""
import sys

import numpy as np
from scipy.stats import wilcoxon

import common as C


def errors(scene, G, path):
    """T x 12 (m), of the estimated person closest to the annotated one; NaN where there is none within 0.5 m"""
    d, E = dict(np.load(path)), np.full((len(G), 12), np.nan)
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
        takes = {m: [] for m in methods[1:]}
        for n in nets:
            E = {m: errors(scene, G, C.result_path(s, m, n, '2d', cameras)) for m in methods}
            for m in methods[1:]:
                both = np.isfinite(E[m]) & np.isfinite(E[methods[0]])
                at = [both & (scene.segment == k)[:, None] for k in range(scene.segment.max() + 1)]
                takes[m].append([1000 * (E[methods[0]][b].mean() - E[m][b].mean()) if b.sum() > 100 else np.nan for b in at])
        for m, d in takes.items():
            D[m].append(np.nanmean(d, axis=0))
    for m, d in D.items():
        by_scene, d = ' '.join('%+.1f' % np.nanmean(x) for x in d), np.concatenate(d)
        d = d[np.isfinite(d)]
        boot = np.mean(d[rng.randint(len(d), size=(5000, len(d)))], axis=1)
        print('%s - %-10s %+6.1f mm [%+.1f, %+.1f]  better in %d of %d takes  p = %.1g  by scene: %s' % (
            methods[0], m, d.mean(), *np.percentile(boot, [2.5, 97.5]), (d < 0).sum(), len(d), wilcoxon(d).pvalue, by_scene))


if __name__ == '__main__':
    import warnings
    warnings.simplefilter('ignore')
    main()
