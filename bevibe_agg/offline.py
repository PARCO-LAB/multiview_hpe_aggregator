"""Offline, deterministic run of the aggregator on bench recordings (same inputs as bench/replay.py), in seconds.

Messages are fed in timestamp order as if they arrived without delay; the output is written like bench/run.sh does
(`{"rx_ms", "msg"}` per line), so mqtt_maeve_cpp/tool/eval_aggregator.py and eval_multi.py score it directly.

    .venv/bin/python -m bevibe_agg.offline --out bench/out/panoptic/x_agg.jsonl --set fusion.method=median \
        befine/k6/3d=bench/panoptic/data/k6_new.json.gz befine/k6/3d/smplx=bench/panoptic/data/k6_smplx.json.gz \
        befine/k6/3d/meta=bench/panoptic/data/k6_meta.json ...
"""
import argparse
import gzip
import json
import time

from .aggregator import Params
from .config import apply, parse_sets
from .pipeline import Pipeline


def _load(path):
    return json.load(gzip.open(path, 'rt') if path.endswith('.gz') else open(path))


def bases_from_topics(topics, suffix):
    out = []
    for t in topics:
        for tail in ('/meta', '/smplx'):
            if t.endswith(tail):
                t = t[:-len(tail)]
        if suffix and t.endswith(suffix):
            t = t[:-len(suffix)]
        if t not in out:
            out.append(t)
    return out


def load_messages(pairs):
    retained, msgs = [], []
    for pair in pairs:
        topic, path = pair.split('=', 1)
        data = _load(path)
        if isinstance(data, dict):
            retained.append((topic, data))
        else:
            msgs += [(float(m['timestamp']), k, topic, m) for k, m in enumerate(data)]
    msgs.sort(key=lambda x: (x[0], x[2], x[1]))
    return retained, [(topic, m) for _, _, topic, m in msgs]


def run(pairs, params: Params, suffix='/3d', source='auto', min_conf=0.0, preloaded=None, smplx_model='',
        smplx_params=None):
    retained, msgs = preloaded if preloaded is not None else load_messages(pairs)
    pipe = Pipeline(bases_from_topics([p.split('=', 1)[0] for p in pairs], suffix), params, suffix, source,
                    min_conf, smplx_model=smplx_model, smplx_params=smplx_params)
    out = []
    for topic, m in retained + msgs:
        r = pipe.feed(topic, m)
        if r is not None:
            out.append(r)
    return out


def write(out, path):
    with open(path, 'w') as f:
        for m in out:
            f.write(json.dumps({'rx_ms': m['timestamp'], 'msg': m}) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('pairs', nargs='+', help='topic=file')
    ap.add_argument('--out', required=True)
    ap.add_argument('--suffix', default='/3d')
    ap.add_argument('--source', default='auto', choices=['auto', 'legacy', 'smplx'])
    ap.add_argument('--min-conf', type=float, default=0.0)
    ap.add_argument('--smplx-model', default='', help='SMPLX_NEUTRAL.npz: also output SMPL-X per person')
    ap.add_argument('--set', action='append', default=[], help='section.name=value, e.g. fusion.method=median')
    args = ap.parse_args()
    params = apply(Params(), parse_sets(args.set))
    t0 = time.time()
    out = run(args.pairs, params, args.suffix, args.source, args.min_conf, smplx_model=args.smplx_model)
    write(out, args.out)
    people = sum(1 for m in out if m['con'])
    print('%d messages (%d with people) in %.1f s -> %s' % (len(out), people, time.time() - t0, args.out))


if __name__ == '__main__':
    main()
