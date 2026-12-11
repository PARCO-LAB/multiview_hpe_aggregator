"""Live entry point of the new aggregator (bevibe_agg): MQTT in (edge nodes), MQTT or Kafka out.

Reads the same INI as multip_aggregator.py (production ConfigMap): [SUBSCRIBE-COMMUNICATION] broker and `topic` (JSON
list of the cameras' base topics, e.g. befine/jetsonzed05), [PUBLISH-COMMUNICATION] (communicator mqtt|kafka,
broker, topic, auth, protocol, sasl_mechanism). An optional [BEVIBE] section holds the new options:
  input-suffix = /3d     # appended to each base topic (production edge nodes publish on <base>/3d; replaces the old
                         # ENABLE_PATCH_FOR_ICE constant). Empty = read <base> (the 2.5D republisher output).
  source = auto          # auto | legacy | smplx (see bevibe_agg/inputs.py)
  min-conf = 0           # keypoints below this confidence are ignored (smplx stream only)
  fusion.method = ray    # and any other bevibe_agg parameter: assoc.*, fusion.*, track.*
  smplx-model =          # SMPLX_NEUTRAL.npz (licensed: mount it, never bake it into a public image). When set, each
                         # person also gets its SMPL-X parameters (bevibe_agg/smplx_fit.py), as a `smplx` field next
                         # to `keypoints` and `body_id` in `con` ...
  smplx-topic =          # ... or, when set, on this separate topic (same publisher), as an edge-node format v1 frame
                         # message: {"version", "node": "aggregator", "frame_id", "timestamp", "frame": "world",
                         # "people": [{"id": body_id, "pelvis", "global_orient", "body_pose", ...}]}; `con` unchanged.
  smplx-joints = 55      # SMPL-X joints per person in the SMPL-X output (0 = none, 22 = body, 55 = all)
  smplx-max-backlog = 30 # skip the SMPL-X fit of a step when more input messages than this are waiting (the fit
                         # costs ~2-3 ms per person: with many people it would make the keypoints fall behind)
`--set key=value` on the command line overrides them.

    python3 bevibe_aggregator.py --config /mnt/nas/config.ini [--publisher kafka|mqtt|none] [--log INFO]
"""
import argparse
import configparser
import json
import logging
import queue
import sys
import time

import paho.mqtt.client as mqtt

from bevibe_agg.aggregator import Params
from bevibe_agg.config import apply, describe, parse_sets
from bevibe_agg.pipeline import Pipeline
from bevibe_agg.smplx_fit import SmplxParams

log = logging.getLogger('bevibe')
OPTION_KEYS = ('input-suffix', 'source', 'min-conf', 'smplx-model', 'smplx-topic', 'smplx-joints',
               'smplx-max-backlog')


def _unquote(s):
    s = (s or '').strip()
    return s[1:-1] if len(s) >= 2 and s[0] == s[-1] and s[0] in '"\'' else s


def _auth(sec):
    v = sec.get('auth', 'true').strip().lower()
    return v not in ('false', '0', 'no', '')


class MqttPublisher:
    def __init__(self, sec):
        self.topic = sec.get('topic') or '/aggregator'
        self.client = mqtt.Client(client_id=sec.get('clientid', '') or '')
        if _auth(sec) and sec.get('username'):
            self.client.username_pw_set(sec.get('username'), _unquote(sec.get('password')))
        self.client.connect(sec['broker-ip'], sec.getint('port', 1883))
        self.client.loop_start()

    def publish(self, msg, topic=None):
        self.client.publish(topic or self.topic, json.dumps(msg), qos=0)


class KafkaPublisher:
    def __init__(self, sec):
        from kafka import KafkaProducer
        self.topic = sec.get('topic')
        kw = dict(bootstrap_servers=['%s:%s' % (sec['broker-ip'], sec.get('port', '9092'))],
                  value_serializer=lambda x: json.dumps(x).encode('utf-8'))
        if _auth(sec):
            kw.update(security_protocol=sec.get('protocol') or 'SASL_PLAINTEXT',
                      sasl_mechanism=sec.get('sasl_mechanism') or 'SCRAM-SHA-512', api_version=(0, 11, 5),
                      sasl_plain_username=sec.get('username'), sasl_plain_password=_unquote(sec.get('password')))
        self.producer = KafkaProducer(**kw)

    def publish(self, msg, topic=None):
        self.producer.send(topic or self.topic, value=msg)
        self.producer.flush()


def split_smplx(msg, seq):
    """Moves the `smplx` fields out of `con` into an edge-node format v1 frame message."""
    people = []
    for p in msg['con']:
        s = p.pop('smplx', None)
        if s is not None:
            people.append(dict(id=p['body_id'], **s))
    return {'version': 1, 'node': 'aggregator', 'frame_id': seq, 'timestamp': msg['timestamp'], 'frame': 'world',
            'people': people}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', default='defconfig.ini')
    ap.add_argument('--publisher', choices=['mqtt', 'kafka', 'none'], help='default: [PUBLISH-COMMUNICATION] communicator')
    ap.add_argument('--subscriber', choices=['mqtt'], default='mqtt', help='only mqtt (kept for multip_aggregator compatibility)')
    ap.add_argument('--log', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'FATAL'])
    ap.add_argument('--set', action='append', default=[], help='parameter override, e.g. fusion.method=median')
    args = ap.parse_args()
    logging.basicConfig(level=getattr(logging, args.log), format='[%(asctime)s] %(name)s %(levelname)s: %(message)s')

    cfg = configparser.ConfigParser(allow_no_value=True)
    if not cfg.read(args.config):
        log.fatal('configuration file %s not found', args.config)
        return 1
    sub = cfg['SUBSCRIBE-COMMUNICATION']
    opts = dict(cfg['BEVIBE']) if cfg.has_section('BEVIBE') else {}
    items = [(k, v) for k, v in opts.items() if k not in OPTION_KEYS] + parse_sets(args.set)
    for k, v in parse_sets(args.set):
        if k in OPTION_KEYS:
            opts[k] = v
    params = apply(Params(), [(k, v) for k, v in items if k not in OPTION_KEYS])
    suffix = opts.get('input-suffix', '/3d') or ''
    smplx_model = opts.get('smplx-model') or ''
    smplx_topic = opts.get('smplx-topic') or ''
    pipe = Pipeline(json.loads(sub['topic']), params, suffix, opts.get('source', 'auto'),
                    float(opts.get('min-conf', 0) or 0), smplx_model=smplx_model,
                    smplx_params=SmplxParams(joints=int(opts.get('smplx-joints', 55) or 0)))
    if smplx_model:
        log.info('SMPL-X output %s', 'on topic %s' % smplx_topic if smplx_topic else 'in con[].smplx')
    log.info('parameters: %s', json.dumps(describe(params)))

    pub_kind = args.publisher or (cfg['PUBLISH-COMMUNICATION'].get('communicator') if cfg.has_section('PUBLISH-COMMUNICATION') else 'none')
    publisher = None
    if pub_kind == 'mqtt':
        publisher = MqttPublisher(cfg['PUBLISH-COMMUNICATION'])
    elif pub_kind == 'kafka':
        publisher = KafkaPublisher(cfg['PUBLISH-COMMUNICATION'])

    inbox = queue.Queue(maxsize=10000)
    client = mqtt.Client(client_id=sub.get('clientid', '') or '')
    if _auth(sub) and sub.get('username'):
        client.username_pw_set(sub.get('username'), _unquote(sub.get('password')))
    qos = sub.getint('qos', 0)

    def on_connect(c, userdata, flags, rc):
        log.info('connected to %s (rc=%s), subscribing %s', sub['broker-ip'], rc, pipe.topics())
        for t in pipe.topics():
            c.subscribe(t, qos)

    def on_message(c, userdata, msg):
        try:
            inbox.put_nowait((msg.topic, msg.payload))
        except queue.Full:
            log.warning('input queue full, dropping a message')

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(sub['broker-ip'], sub.getint('port', 1883))
    client.loop_start()

    max_backlog = int(opts.get('smplx-max-backlog', 30) or 0)
    n_in = n_out = n_skip = 0
    t_report = time.time()
    while True:
        topic, payload = inbox.get()
        n_in += 1
        try:
            fit = not smplx_model or inbox.qsize() <= max_backlog
            out = pipe.feed(topic, payload, smplx=fit)
        except Exception:
            log.exception('message on %s skipped', topic)
            continue
        if out is not None:
            n_out += 1
            n_skip += int(bool(smplx_model) and not fit)
            extra = split_smplx(out, n_out) if smplx_model and smplx_topic else None
            if publisher is not None:
                publisher.publish(out)
                if extra is not None:
                    publisher.publish(extra, smplx_topic)
            log.debug('t=%s people=%d', out['timestamp'], len(out['con']))
        if time.time() - t_report > 10:
            log.info('in %d msgs, out %d msgs, queue %d, tracks %d%s', n_in, n_out, inbox.qsize(), len(pipe.agg.tracks),
                     ', SMPL-X skipped %d steps' % n_skip if smplx_model else '')
            t_report = time.time()


if __name__ == '__main__':
    sys.exit(main())
