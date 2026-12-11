"""Compares configurations of the new aggregator (bevibe_agg) offline on both benches, in parallel.

Each configuration is `label:key=value,key=value,...` where the keys are the bevibe_agg parameters (`assoc.*`,
`fusion.*`, `track.*`) plus `source` (auto|legacy|smplx), `min_conf` and `meta` (0 = drop the <topic>/meta messages,
i.e. no camera positions, as with the edge nodes in format=legacy). Outputs go to
bench/out/offline/<bench>/<label>_agg.jsonl, scores to bench/out/offline/sweep_<timestamp>.json. A bench is a folder of
bench/ with cfg/cameras and data/ (see bench_pairs); `vicon` is scored against the Vicon take, any other bench
against its data/gt.json.gz. Scoring uses
mqtt_maeve_cpp/tool/eval_aggregator.py (Vicon) and eval_multi.py (Panoptic), as for the live bench.

    .venv/bin/python bench/sweep.py 'default:' 'median:fusion.method=median' 'legacy:source=legacy' \
        [--bench vicon panoptic] [--jobs 8]
    .venv/bin/python bench/sweep.py --grid methods     # a predefined grid (see GRIDS)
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

NAS = os.path.expanduser('~/nas/BEFINE/validation_04_02_2022')


def bench_pairs(bench):
    """topic=file pairs of a bench folder: cameras from cfg/cameras, recordings data/<cam>*_new.json[.gz],
    data/<cam>*_smplx.json[.gz], data/<cam>_meta.json."""
    root = os.path.join(REPO, 'bench', bench)
    cams = [c.strip() for c in open(os.path.join(root, 'cfg', 'cameras')) if c.strip()]
    pairs = []
    for cam in cams:
        for kind, pattern in (('3d', '%s_*new.json*'), ('3d/smplx', '%s_*smplx.json*'), ('3d/meta', '%s_meta.json')):
            found = sorted(glob.glob(os.path.join(root, 'data', pattern % cam)))
            found = [f for f in found if os.path.basename(f).split('_')[0] == cam]
            if found:
                pairs.append('befine/%s/%s=%s' % (cam, kind, found[0]))
            elif kind == '3d':
                raise FileNotFoundError('no recording for camera %s in %s/data' % (cam, root))
    return pairs


GRIDS = {
    'methods': ['%s-%s:fusion.method=%s,track.filter=%s' % (m, f, m, f)
                for m in ('median', 'mean', 'wmean', 'robust', 'ray') for f in ('none', 'ema', 'kalman')]
               + ['legacy-median-none:source=legacy,fusion.method=median,track.filter=none',
                  'legacy-ray-kalman:source=legacy,fusion.method=ray,track.filter=kalman'],
}

_DATA = {}


def parse_config(spec):
    label, _, rest = spec.partition(':')
    opts, sets = {'source': 'auto', 'min_conf': 0.0, 'meta': True}, []
    for kv in filter(None, rest.split(',')):
        k, _, v = kv.partition('=')
        if k in ('source',):
            opts[k] = v
        elif k == 'min_conf':
            opts[k] = float(v)
        elif k == 'meta':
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
    bench, spec = args
    label, opts, sets = parse_config(spec)
    params = apply(Params(), sets)
    t0 = time.time()
    retained, msgs = _DATA[bench]
    if not opts['meta']:
        retained = [(t, m) for t, m in retained if not t.endswith('/meta')]
    out = run(_DATA[bench + '_pairs'], params, '/3d', opts['source'], opts['min_conf'], preloaded=(retained, msgs))
    dt = time.time() - t0
    od = os.path.join(REPO, 'bench/out/offline', bench)
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, label + '_agg.jsonl')
    write(out, path)
    r = evaluate(bench, path)
    r.update(bench=bench, label=label, spec=spec, run_s=dt, messages=len(out))
    return r


def table(results):
    for bench in dict.fromkeys(r['bench'] for r in results):
        rs = [r for r in results if r['bench'] == bench]
        if not rs:
            continue
        print('\n== %s ==' % bench)
        if bench == 'vicon':
            print('%-34s %7s %7s %6s %6s %6s' % ('label', 'median', 'mpjpe', 'pck10', 'pck20', 'cover'))
            for r in sorted(rs, key=lambda r: r['median_cm']):
                print('%-34s %7.2f %7.2f %5.0f%% %5.0f%% %5.0f%%' % (
                    r['label'], r['median_cm'], r['mpjpe_cm'], 100 * r['pck10'], 100 * r['pck20'],
                    100 * r['coverage']))
        else:
            print('%-34s %6s %6s %5s %6s %7s %7s %6s' % ('label', 'DetRe', 'DetPr', 'IDsw', 'MOTA', 'median',
                                                        'mpjpe', 'pck10'))
            for r in sorted(rs, key=lambda r: (-r['mota'], r['median_cm'])):
                print('%-34s %5.1f%% %5.1f%% %5d %5.1f%% %7.2f %7.2f %5.0f%%' % (
                    r['label'], 100 * r['det_recall'], 100 * r['det_precision'], r['id_switches'],
                    100 * r['mota'], r['median_cm'], r['mpjpe_cm'], 100 * r['pck10']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('configs', nargs='*')
    ap.add_argument('--grid', choices=sorted(GRIDS))
    ap.add_argument('--bench', nargs='+', default=['vicon', 'panoptic'])
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    configs = list(args.configs) + (GRIDS[args.grid] if args.grid else [])
    if not configs:
        configs = ['default:']
    for bench in args.bench:
        _DATA[bench + '_pairs'] = bench_pairs(bench)
        _DATA[bench] = load_messages(_DATA[bench + '_pairs'])
    tasks = [(b, c) for b in args.bench for c in configs]
    with mp.get_context('fork').Pool(args.jobs) as pool:
        results = pool.map(job, tasks, chunksize=1)
    table(results)
    path = os.path.join(REPO, 'bench/out/offline', 'sweep_%s.json' % time.strftime('%Y%m%d-%H%M%S'))
    json.dump(results, open(path, 'w'), indent=1)
    print('\n-> %s' % path)


if __name__ == '__main__':
    main()
