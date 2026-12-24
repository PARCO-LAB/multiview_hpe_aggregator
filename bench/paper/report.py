"""The tables of the paper, in Markdown, from everything in results/:

    .venv/bin/python bench/paper/report.py [--only panoptic,h36m] [--ablation] [--metrics mpjpe,pck100]

One table per dataset, input and set of cameras: a row per method, a column per 2D network, scenes pooled. - : not all the scenes
are there yet. Bold: the best.
"""
import argparse
import os
from multiprocessing import Pool

import common as C

OPENCAP = ['opencap_s%d_0' % i for i in (2, 3, 4, 5, 7, 8, 9, 10, 11)]
PANOPTIC = ['panoptic_' + s for s in ('office1', 'office2', 'haggling', 'ultimatum')]
FIVE, THREE, TWO = 'k6+k7+k8+k9+k10', 'k6+k8+k10', 'k6+k10'
FOUR_NETS = ['yolo26n', 'yolo26x', 'vitpose', 'multihmr']
DATASETS = {            # scenes, sets of cameras, networks
    'panoptic': (PANOPTIC, ['all', FIVE, THREE, TWO], FOUR_NETS),
    'h36m': (['h36m_s9', 'h36m_s11'], ['all', 'c54138969+c55011271+c58860488', 'c54138969+c55011271'], FOUR_NETS),
    'shelf': (['shelf'], ['all', 's0+s1+s2'], FOUR_NETS),
    'opencap': (OPENCAP, ['all', 'c1+c2+c3', 'c1+c3'], FOUR_NETS),
    'panoptic_hidden': (PANOPTIC, [FIVE, THREE, TWO], ['vitpose-occ']),
    'opencap_hidden': (OPENCAP, ['c1+c2+c3', 'c1+c3'], ['vitpose-occ']),
    'many_cameras': (['panoptic_office2_hd'], [   # each set contains the smaller ones; the next camera is always the farthest from them
        'h00+h15',
        'h00+h14+h15',
        'h00+h06+h09+h14+h15',
        'h00+h04+h06+h09+h14+h15+h19+h25+h26+h28',
        'h00+h03+h04+h06+h08+h09+h14+h15+h19+h23+h24+h25+h26+h27+h28+h30',
        'all',
    ], ['yolo26x', 'vitpose']),
    # Opened after mapik2 was chosen
    'h36m_new': (['h36m_s6', 'h36m_s8'], ['all', 'c54138969+c55011271+c58860488', 'c54138969+c55011271'], ['yolo26x', 'vitpose']),
    'h36m_more': (['h36m_s1', 'h36m_s5', 'h36m_s7'], ['all', 'c54138969+c55011271+c58860488', 'c54138969+c55011271'], ['yolo26x', 'vitpose']),
    'h36m_five': (['h36m_s1', 'h36m_s5', 'h36m_s6', 'h36m_s7', 'h36m_s8'], ['all', 'c54138969+c55011271+c58860488', 'c54138969+c55011271'], ['yolo26x', 'vitpose']),
    'learned': (PANOPTIC, ['all', FIVE, THREE, TWO], ['images', 'vitpose']),        # VoxelPose, from the images
    'tools': (['panoptic_tools'], ['all', 'k1+k3+k5', 'k1+k5'], ['yolo26x', 'vitpose']),
    'dev': (['dev_haggling', 'dev_ultimatum', 'dev_sports', 'dev_build'], ['all', THREE, TWO], ['yolo26s', 'vitpose']),
}
METHODS = ['mapik2', 'mapik2-offline', 'mapik', 'mapik+mono', 'qpik', 'mean', 'rpt', 'mvpose', 'pose2sim', 'openptrack', 'kwon', 'cotton', 'voxelpose']


def load(job):
    try:
        return job, C.scored(job[0], C.result_path(*job))
    except FileNotFoundError:
        return job, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only')
    ap.add_argument('--metrics', default='mpjpe,pck100')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--ablation', action='store_true', help='every variant of mapik2 that has results, instead of the methods')
    ap.add_argument('--processes', type=int, default=4)
    a = ap.parse_args()
    metrics = a.metrics.split(',')
    for name in (a.only.split(',') if a.only else DATASETS):
        scenes, sets, nets = DATASETS[name]
        methods = a.methods.split(',')
        if a.ablation:
            methods = sorted({f.split('__')[0] for f in os.listdir(os.path.join(C.RESULTS, scenes[0])) if f.startswith('mapik2')})
        jobs = [(s, m, n, k, c) for s in scenes for m in methods for n in nets for k in ('2d', '3d') for c in sets]
        with Pool(a.processes) as p:
            R = dict(p.imap_unordered(load, [j for j in jobs if os.path.exists(C.result_path(*j))], chunksize=4))
        for k in ('2d', '3d'):
            for c in sets:
                rows = {}
                for m in methods:
                    cells = [[R.get((s, m, n, k, c)) for s in scenes] for n in nets]
                    if any(all(x) for x in cells):
                        rows[m] = [C.summary(C.pool(x)) if all(x) else None for x in cells]
                        if all(all(x) for x in cells) and len(nets) > 1:
                            rows[m].append(C.summary(C.pool([y for x in cells for y in x])))
                        else:
                            rows[m].append(None)
                if not rows:
                    continue
                n_cams = len(C.Scene(scenes[0]).cameras) if c == 'all' else c.count('+') + 1
                print('\n**%s, %s, %d cameras** (%s)\n' % (name, k.upper(), n_cams, ' / '.join(metrics)))
                print('| | ' + ' | '.join(nets + ['all']) + ' |\n|---|' + '---|' * (len(nets) + 1))
                for m, r in rows.items():
                    out = []
                    for i, x in enumerate(r):
                        cell = []
                        for q in metrics:
                            if x is None or x[q] is None:
                                cell.append('-')
                                continue
                            v = [y[i][q] for y in rows.values() if y[i] is not None and y[i][q] is not None]
                            best = (max if q.startswith(('pck', 'recall', 'f1')) else min)(v)
                            cell.append(('**%.1f**' if x[q] == best else '%.1f') % x[q])
                        out.append(' / '.join(cell))
                    print('| %s | %s |' % (m, ' | '.join(out)))


if __name__ == '__main__':
    main()
