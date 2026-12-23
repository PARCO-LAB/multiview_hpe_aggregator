"""Compares configurations of the new aggregator (bevibe_agg) offline on both benches, in parallel.

Each configuration is `label:key=value,key=value,...` where the keys are the bevibe_agg parameters (`assoc.*`,
`fusion.*`, `track.*`) plus `source` (auto|legacy|smplx), `min_conf`, `meta` (0 = drop the <topic>/meta messages,
i.e. no camera positions, as with the edge nodes in format=legacy) and `smplx` (1 = also fit SMPL-X, model from
$SMPLX_MODEL or the NAS; the score then also has `smplx_fk`, the same metrics on the SMPL-X joints) with
`smplx_solver` (auto|numba|batch|python, see bevibe_agg/smplx_fit.py). Outputs go to
bench/out/offline/<bench>/<label>_agg.jsonl, scores to bench/out/offline/sweep_<timestamp>.json. A bench is a folder of
bench/ with cfg/cameras and data/ (see bench_pairs); `vicon` is scored against the Vicon take, any other bench
against its data/gt.json.gz. Scoring uses
mqtt_maeve_cpp/tool/eval_aggregator.py (Vicon) and eval_multi.py (Panoptic), as for the live bench.

    .venv/bin/python bench/sweep.py 'default:' 'median:fusion.method=median' 'legacy:source=legacy' \
        [--bench vicon panoptic] [--jobs 8]
    .venv/bin/python bench/sweep.py --grid methods     # a predefined grid (see GRIDS)
    .venv/bin/python bench/sweep.py --bench panoptic --src new yolo26s vitpose    # same frames, other pose networks
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TOOLS = os.path.join(os.path.dirname(REPO), 'mqtt_maeve_cpp', 'tool')
sys.path.insert(0, TOOLS)

from bevibe_agg.aggregator import Params  # noqa: E402
from bevibe_agg.config import apply  # noqa: E402
from bevibe_agg.offline import load_messages, run, write  # noqa: E402
from bevibe_agg.smplx_fit import SmplxParams  # noqa: E402

NAS = os.path.expanduser('~/nas/BEFINE/validation_04_02_2022')
SMPLX_MODEL = os.environ.get('SMPLX_MODEL', os.path.expanduser('~/nas/HUMAN_MODEL/SMPL_MODELS/SMPLX_NEUTRAL.npz'))


def bench_pairs(bench, src='new'):
    """topic=file pairs of a bench folder: cameras from cfg/cameras, recordings data/<cam>*_<src>.json[.gz],
    data/<cam>*_smplx.json[.gz] (same run as new, only with it), data/<cam>_meta.json."""
    root = os.path.join(REPO, 'bench', bench)
    cams = [c.strip() for c in open(os.path.join(root, 'cfg', 'cameras')) if c.strip()]
    pairs = []
    for cam in cams:
        for kind, pattern in (('3d', '%s_*' + src + '.json*'), ('3d/smplx', '%s_*smplx.json*'), ('3d/meta', '%s_meta.json')):
            if kind == '3d/smplx' and src != 'new':
                continue
            found = sorted(glob.glob(os.path.join(root, 'data', pattern % cam)))
            found = [f for f in found if os.path.basename(f).split('_')[0] == cam]
            if found:
                pairs.append('befine/%s/%s=%s' % (cam, kind, found[0]))
            elif kind == '3d':
                raise FileNotFoundError('no %s recording for camera %s in %s/data' % (src, cam, root))
    return pairs


GRIDS = {
    'panoptic': ['default:', 'legacy-meta:source=legacy', 'legacy-nometa:source=legacy,meta=0',
                 'median:fusion.method=median', 'robust:fusion.method=robust', 'ema:track.filter=ema',
                 'kalman:track.filter=kalman', 'torso:assoc.torso_only=1', 'gate03:assoc.gate=0.3',
                 'gate08:assoc.gate=0.8', 'cluster03:assoc.cluster_dist=0.3', 'newviews3:assoc.min_views_new=3',
                 'merge015:assoc.merge_dist=0.15', 'minconf03:min_conf=0.3', 'smplx:smplx=1'],
    'methods': ['%s-%s:fusion.method=%s,track.filter=%s' % (m, f, m, f)
                for m in ('median', 'mean', 'wmean', 'robust', 'ray') for f in ('none', 'ema', 'kalman')]
               + ['legacy-median-none:source=legacy,fusion.method=median,track.filter=none',
                  'legacy-ray-kalman:source=legacy,fusion.method=ray,track.filter=kalman'],
}

_DATA = {}


def parse_config(spec):
    label, _, rest = spec.partition(':')
    opts, sets = {'source': 'auto', 'min_conf': 0.0, 'meta': True, 'smplx': False, 'smplx_solver': 'auto'}, []
    for kv in filter(None, rest.split(',')):
        k, _, v = kv.partition('=')
        if k in ('source', 'smplx_solver'):
            opts[k] = v
        elif k == 'min_conf':
            opts[k] = float(v)
        elif k in ('meta', 'smplx'):
            opts[k] = v.lower() in ('1', 'true', 'yes')
        else:
            sets.append((k, v))
    return label, opts, sets


def evaluate(bench, path):
    if bench == 'vicon':
        from eval_aggregator import load_aggregated
        from eval_vicon import errors, load_vicon, summary, sync
        if 'vicon' not in _DATA.setdefault('gt', {}):
            _DATA['gt']['vicon'] = load_vicon(os.path.join(NAS, 'json_vicon/s0/lift.json'))
        vicon = _DATA['gt']['vicon']
        ts, pts = load_aggregated(path)
        off = sync(ts, pts, vicon)
        r = summary('', errors(ts, pts, vicon, off))
        r.pop('per_joint_cm', None)
        return r
    import eval_multi
    if bench not in _DATA.setdefault('gt', {}):
        _DATA['gt'][bench] = eval_multi.load_gt(os.path.join(REPO, 'bench', bench, 'data', 'gt.json.gz'))
    gt = _DATA['gt'][bench]
    pred = eval_multi.load_aggregated(path)
    off = eval_multi.sync(gt, pred, 100.0, 0.5)
    r = eval_multi.evaluate(gt, pred, off, 100.0, 0.5)
    r['offset_ms'] = off
    return r


def job(args):
    bench, src, spec = args
    label, opts, sets = parse_config(spec)
    if src != 'new':
        label = src + '-' + label
    params = apply(Params(), sets)
    t0 = time.time()
    retained, msgs = _DATA[bench, src]
    if not opts['meta']:
        retained = [(t, m) for t, m in retained if not t.endswith('/meta')]
    out = run(_DATA[bench + '_pairs', src], params, '/3d', opts['source'], opts['min_conf'], preloaded=(retained, msgs),
              smplx_model=SMPLX_MODEL if opts['smplx'] else '', smplx_params=SmplxParams(solver=opts['smplx_solver']))
    dt = time.time() - t0
    od = os.path.join(REPO, 'bench/out/offline', bench)
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, label + '_agg.jsonl')
    write(out, path)
    r = evaluate(bench, path)
    if opts['smplx']:
        fk = os.path.join(od, label + '-fk_agg.jsonl')
        write(smplx_as_keypoints(out), fk)
        r['smplx_fk'] = evaluate(bench, fk)
    r.update(bench=bench, src=src, label=label, spec=spec, run_s=dt, messages=len(out))
    return r


def smplx_as_keypoints(out):
    """The output with each person's keypoints replaced by its SMPL-X joints (same body_id; NaN where SMPL-X has no
    joint at the keypoint: nose, ears; NaN for the whole person if there was no fit)."""
    import numpy as np
    from bevibe_agg.joints import J, MIDPOINTS
    from bevibe_agg.smplx.skeleton import HALPE_TO_SMPLX, J as SJ
    pairs = [(J[k], SJ[v]) for k, v in HALPE_TO_SMPLX.items() if k in J]
    res = []
    for m in out:
        con = []
        for p in m['con']:
            fk = np.full((len(J), 3), np.nan)
            s = p.get('smplx')
            if s is not None and s.get('joints'):
                jt = np.asarray(s['joints'])
                for i, k in pairs:
                    fk[i] = jt[k]
                for name, (a, b) in MIDPOINTS.items():
                    fk[J[name]] = (fk[J[a]] + fk[J[b]]) / 2
            con.append({'keypoints': fk.tolist(), 'body_id': p['body_id']})
        res.append(dict(m, con=con))
    return res


def table(results):
    for bench, src in dict.fromkeys((r['bench'], r['src']) for r in results):
        rs = [r for r in results if (r['bench'], r['src']) == (bench, src)]
        if not rs:
            continue
        print('\n== %s ==' % (bench if src == 'new' else bench + ' / ' + src))
        if bench == 'vicon':
            print('%-34s %7s %7s %6s %6s %6s' % ('label', 'median', 'mpjpe', 'pck10', 'pck20', 'cover'))
            for r in sorted(rs, key=lambda r: r['median_cm']):
                print('%-34s %7.2f %7.2f %5.0f%% %5.0f%% %5.0f%%' % (
                    r['label'], r['median_cm'], r['mpjpe_cm'], 100 * r['pck10'], 100 * r['pck20'],
                    100 * r['coverage']))
                if 'smplx_fk' in r:
                    f = r['smplx_fk']
                    print('%-34s %7.2f %7.2f %5.0f%% %5.0f%% %5.0f%%' % ('  `- SMPL-X joints', f['median_cm'],
                          f['mpjpe_cm'], 100 * f['pck10'], 100 * f['pck20'], 100 * f['coverage']))
        else:
            print('%-34s %6s %6s %5s %6s %7s %7s %6s' % ('label', 'DetRe', 'DetPr', 'IDsw', 'MOTA', 'median',
                                                        'mpjpe', 'pck10'))
            for r in sorted(rs, key=lambda r: (-r['mota'], r['median_cm'])):
                print('%-34s %5.1f%% %5.1f%% %5d %5.1f%% %7.2f %7.2f %5.0f%%  %5.1fs' % (
                    r['label'], 100 * r['det_recall'], 100 * r['det_precision'], r['id_switches'],
                    100 * r['mota'], r['median_cm'], r['mpjpe_cm'], 100 * r['pck10'], r['run_s']))
                if 'smplx_fk' in r:
                    f = r['smplx_fk']
                    print('%-34s %41s %7.2f %7.2f %5.0f%%' % ('  `- SMPL-X joints', '', f['median_cm'], f['mpjpe_cm'],
                                                            100 * f['pck10']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('configs', nargs='*')
    ap.add_argument('--grid', choices=sorted(GRIDS))
    ap.add_argument('--bench', nargs='+', default=['vicon', 'panoptic'], help="bench folders; 'panoptic*' = all")
    ap.add_argument('--src', nargs='+', default=['new'], help='pose network of the recordings: new (edge node), old, or '
                    'a network of bench/make_estimators.py; several = one table each')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    configs = list(args.configs) + (GRIDS[args.grid] if args.grid else [])
    benches = []
    for b in args.bench:  # a pattern (panoptic*) = every bench folder matching it
        found = sorted(os.path.basename(d) for d in glob.glob(os.path.join(REPO, 'bench', b))
                       if os.path.isfile(os.path.join(d, 'cfg', 'cameras')))
        benches += found if '*' in b else [b]
    args.bench = benches
    if not configs:
        configs = ['default:']
    for bench in args.bench:
        for src in args.src:
            _DATA[bench + '_pairs', src] = bench_pairs(bench, src)
            _DATA[bench, src] = load_messages(_DATA[bench + '_pairs', src])
    tasks = [(b, s, c) for b in args.bench for s in args.src for c in configs]
    with mp.get_context('fork').Pool(args.jobs) as pool:
        results = pool.map(job, tasks, chunksize=1)
    table(results)
    path = os.path.join(REPO, 'bench/out/offline', 'sweep_%s.json' % time.strftime('%Y%m%d-%H%M%S'))
    json.dump(results, open(path, 'w'), indent=1)
    print('\n-> %s' % path)


if __name__ == '__main__':
    main()
