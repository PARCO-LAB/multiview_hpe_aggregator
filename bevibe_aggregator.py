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
  smplx-max-backlog = 3  # skip the SMPL-X fit of a step when more steps than this wait for the output stage (the
                         # keypoints never wait for SMPL-X)
  processes = auto       # true: three processes on three cores, decoder (MQTT in, JSON) -> aggregator (association,
                         # fusion, tracks) -> output (SMPL-X fit, JSON, publish); false: all in one process, which
                         # costs less CPU in total (no data passed between processes). auto: three processes when
                         # at least 2 CPUs are available (container CPU limit included), else one (the ICE pod has 1).
  max-backlog = 60       # when more inputs than this are waiting at a stage (we are late), keep only the latest one
                         # per camera: the aggregator only uses each camera's last frame, so latency stays bounded
  clock-align = true     # put cameras whose clock is off by more than clock-tolerance-ms back on the common clock,
  clock-tolerance-ms = 25  # from the arrival times (bevibe_agg/clock.py); synchronised cameras are never touched
Defaults for [BEVIBE] can come from the INI named by the environment variable BEVIBE_DEFAULTS (the production image
sets it to /opt/bevibe/defaults.ini, deploy/bevibe-ice.ini): its [BEVIBE] options apply first, the config's
[BEVIBE] section overrides them, `--set key=value` on the command line overrides both.

    python3 bevibe_aggregator.py --config /mnt/nas/config.ini [--publisher kafka|mqtt|none] [--log INFO]
"""
import argparse
import configparser
import json
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import time

import paho.mqtt.client as mqtt

from bevibe_agg.aggregator import Params
from bevibe_agg.config import apply, describe, parse_sets
from bevibe_agg.pipeline import OutputStage, Pipeline
from bevibe_agg.smplx_fit import SmplxParams

log = logging.getLogger('bevibe')
OPTION_KEYS = ('input-suffix', 'source', 'min-conf', 'smplx-model', 'smplx-topic', 'smplx-joints',
               'smplx-max-backlog', 'processes', 'max-backlog', 'clock-align', 'clock-tolerance-ms')


def _flag(v, default=True):
    if v is None or str(v).strip() == '':
        return default
    return str(v).strip().lower() in ('1', 'true', 'yes', 'on')


def available_cpus() -> float:
    """CPUs this process may use: the container's CPU limit (cgroup v2 cpu.max or v1 cfs quota) if any, else the
    CPUs it is allowed to run on."""
    n = float(len(os.sched_getaffinity(0))) if hasattr(os, 'sched_getaffinity') else float(os.cpu_count() or 1)
    try:
        quota, period = open('/sys/fs/cgroup/cpu.max').read().split()[:2]
        if quota != 'max':
            return min(n, int(quota) / int(period))
    except (OSError, ValueError):
        try:
            quota = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())
            period = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())
            if quota > 0:
                return min(n, quota / period)
        except (OSError, ValueError):
            pass
    return n


def _clock(opts):
    if not _flag(opts.get('clock-align')):
        return None
    from bevibe_agg.clock import ClockAlign, ClockParams
    return ClockAlign(ClockParams(tolerance_ms=float(opts.get('clock-tolerance-ms') or 25)))


def _report_clock(clock, shown):
    """Logs the clock corrections when they change; returns the new ones."""
    now = clock.describe() if clock is not None else {}
    if set(now) != set(shown) or any(abs(now[c] - shown[c]) > 50 for c in now):
        if now:
            log.warning('camera clocks off, timestamps shifted by (ms): %s', now)
        elif shown:
            log.info('camera clocks back in sync')
    return now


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
        self.client.connect(sec['broker-ip'], int(sec.get('port', 1883) or 1883))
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


def _drain(q, first, max_backlog, key):
    """`first` plus everything already waiting in q. Beyond max_backlog items (we are late) only the latest item per
    key is kept (key None = always kept, e.g. retained meta messages): the aggregator uses the last frame of each
    camera anyway, so the older ones would only cost time. Returns (items, dropped)."""
    items = [first]
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    if max_backlog <= 0 or len(items) <= max_backlog:
        return items, 0
    seen, kept = set(), []
    for it in reversed(items):
        k = key(it)
        if k is None or k not in seen:
            kept.append(it)
            if k is not None:
                seen.add(k)
    kept.reverse()
    return kept, len(items) - len(kept)


def _raw_key(item):
    return None if item[0].endswith('/meta') else item[0]


def _decoded_key(item):
    return item[1].cam if item[0] == 'frame' else None


def _start_mqtt(sub, topics, inbox):
    """Subscriber: puts (topic, payload) in inbox (a queue.Queue) from paho's network thread."""
    client = mqtt.Client(client_id=sub.get('clientid', '') or '')
    if _auth(sub) and sub.get('username'):
        client.username_pw_set(sub.get('username'), _unquote(sub.get('password')))
    qos = int(sub.get('qos', 0) or 0)

    def on_connect(c, userdata, flags, rc):
        log.info('connected to %s (rc=%s), subscribing %s', sub['broker-ip'], rc, topics)
        for t in topics:
            c.subscribe(t, qos)

    def on_message(c, userdata, msg):
        try:
            inbox.put_nowait((msg.topic, msg.payload, time.time() * 1000.0))
        except queue.Full:
            log.warning('input queue full, dropping a message')

    def on_disconnect(c, userdata, rc):
        if rc:
            log.warning('disconnected from %s (rc=%s), reconnecting', sub['broker-ip'], rc)

    client.on_connect = on_connect
    client.on_message = on_message
    client.on_disconnect = on_disconnect
    client.reconnect_delay_set(1, 30)
    # asynchronous: retries until the broker is reachable (e.g. the pod starts before the broker or its DNS name)
    client.connect_async(sub['broker-ip'], int(sub.get('port', 1883) or 1883))
    client.loop_start()
    return client


def _watch_parent():
    """For a child process: returns a function telling whether the parent process is gone (killed, restarted), so
    the child does not linger on the broker."""
    parent = os.getppid()
    return lambda: os.getppid() != parent


def _decoder_main(sub, bases, suffix, source, min_conf, out_q, max_backlog, log_level, opts):
    """Decoder process: MQTT in, JSON parsing and InputDecoder, decoded frames out (('frame', Frame), ('centers',
    {camera: position})). Parsing the edge messages is the largest cost after the aggregator itself (~20% of a core
    with 35 people: each smplx message also carries pose, shape and 55 joints per person)."""
    logging.basicConfig(level=log_level, format='[%(asctime)s] %(name)s-decoder %(levelname)s: %(message)s')
    from bevibe_agg.inputs import InputDecoder
    dec = InputDecoder(bases, suffix, source, min_conf)
    clock = _clock(opts)
    shown = {}
    inbox = queue.Queue(maxsize=20000)
    _start_mqtt(sub, dec.topics(), inbox)
    orphan = _watch_parent()
    n_in = n_drop = 0
    t_report = time.time()
    while True:
        try:
            first = inbox.get(timeout=1.0)
        except queue.Empty:
            first = None
        if orphan():
            return
        if first is not None:
            items, dropped = _drain(inbox, first, max_backlog, _raw_key)
            n_in += len(items) + dropped
            n_drop += dropped
            for topic, payload, arrival in items:
                try:
                    f = dec.feed(topic, payload)
                    if f is not None and clock is not None:
                        f = clock.apply(f, arrival)
                except Exception:
                    log.exception('message on %s skipped', topic)
                    continue
                if f is not None:
                    out_q.put(('frame', f))
                elif topic.endswith('/meta'):
                    out_q.put(('centers', dec.centers()))
        shown = _report_clock(clock, shown)
        if time.time() - t_report > 10:
            log.info('in %d msgs, late-dropped %d, queue %d', n_in, n_drop, inbox.qsize())
            t_report = time.time()


def _output_main(pub_kind, pub, smplx_model, smplx_joints, smplx_topic, in_q, smplx_backlog, max_backlog, log_level):
    """Output process: steps in, SMPL-X fit, JSON encoding and publishing. Skips the fit of a step when more than
    smplx_backlog steps are waiting; beyond max_backlog steps only the latest is published (we are late)."""
    logging.basicConfig(level=log_level, format='[%(asctime)s] %(name)s-output %(levelname)s: %(message)s')
    stage = OutputStage(smplx_model, SmplxParams(joints=smplx_joints))
    publisher = _publisher(pub_kind, pub)
    orphan = _watch_parent()
    n_out = n_skip = n_drop = 0
    t_report = time.time()
    while True:
        try:
            first = in_q.get(timeout=1.0)
        except queue.Empty:
            first = None
        if orphan():
            return
        if first is not None:
            items, dropped = _drain(in_q, first, max_backlog, lambda it: 'step')
            n_drop += dropped
            for step in items:
                fit = bool(smplx_model) and in_q.qsize() <= smplx_backlog
                try:
                    msg = stage.message(step, fit)
                    n_out += 1
                    n_skip += int(bool(smplx_model) and not fit)
                    _publish(publisher, msg, n_out, smplx_model, smplx_topic)
                except Exception:
                    log.exception('step at %s not published', step.t)
        if time.time() - t_report > 10:
            log.info('out %d msgs, queue %d steps, late-dropped %d%s', n_out, in_q.qsize(), n_drop,
                     ', SMPL-X skipped %d steps' % n_skip if smplx_model else '')
            t_report = time.time()


def _publisher(kind, sec):
    if kind == 'mqtt':
        return MqttPublisher(sec)
    if kind == 'kafka':
        return KafkaPublisher(sec)
    return None


def _publish(publisher, msg, seq, smplx_model, smplx_topic):
    extra = split_smplx(msg, seq) if smplx_model and smplx_topic else None
    if publisher is not None:
        publisher.publish(msg)
        if extra is not None:
            publisher.publish(extra, smplx_topic)
    log.debug('t=%s people=%d', msg['timestamp'], len(msg['con']))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', default='defconfig.ini')
    ap.add_argument('--publisher', choices=['mqtt', 'kafka', 'none'], help='default: [PUBLISH-COMMUNICATION] communicator')
    ap.add_argument('--subscriber', choices=['mqtt'], default='mqtt', help='only mqtt (kept for multip_aggregator compatibility)')
    ap.add_argument('--log', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'FATAL'])
    ap.add_argument('--set', action='append', default=[], help='parameter override, e.g. fusion.method=median')
    args = ap.parse_args()
    level = getattr(logging, args.log)
    logging.basicConfig(level=level, format='[%(asctime)s] %(name)s %(levelname)s: %(message)s')

    cfg = configparser.ConfigParser(allow_no_value=True)
    if not cfg.read(args.config):
        log.fatal('configuration file %s not found', args.config)
        return 1
    sub = dict(cfg['SUBSCRIBE-COMMUNICATION'])
    pub = dict(cfg['PUBLISH-COMMUNICATION']) if cfg.has_section('PUBLISH-COMMUNICATION') else {}
    opts = {}
    defaults = os.environ.get('BEVIBE_DEFAULTS')
    if defaults:
        dcfg = configparser.ConfigParser(allow_no_value=True)
        if not dcfg.read(defaults):
            log.fatal('BEVIBE_DEFAULTS: %s not found', defaults)
            return 1
        if dcfg.has_section('BEVIBE'):
            opts.update(dcfg['BEVIBE'])
        log.info('defaults from %s', defaults)
    if cfg.has_section('BEVIBE'):
        opts.update(cfg['BEVIBE'])
    items = [(k, v) for k, v in opts.items() if k not in OPTION_KEYS] + parse_sets(args.set)
    for k, v in parse_sets(args.set):
        if k in OPTION_KEYS:
            opts[k] = v
    params = apply(Params(), [(k, v) for k, v in items if k not in OPTION_KEYS])
    suffix = opts.get('input-suffix', '/3d') or ''
    source = opts.get('source', 'auto')
    min_conf = float(opts.get('min-conf', 0) or 0)
    smplx_model = opts.get('smplx-model') or ''
    smplx_topic = opts.get('smplx-topic') or ''
    smplx_joints = int(opts.get('smplx-joints', 55) or 0)
    smplx_backlog = int(opts.get('smplx-max-backlog', 3) or 0)
    max_backlog = int(opts.get('max-backlog', 60) or 0)
    procs_opt = str(opts.get('processes') or 'auto').strip().lower()
    cpus = available_cpus()
    parallel = cpus >= 2 if procs_opt == 'auto' else _flag(procs_opt)
    log.info('%.1f CPUs available: %s', cpus, 'three processes' if parallel else 'one process')
    pub_kind = args.publisher or pub.get('communicator') or 'none'
    bases = json.loads(sub['topic'])
    if smplx_model:
        log.info('SMPL-X output %s', 'on topic %s' % smplx_topic if smplx_topic else 'in con[].smplx')
    log.info('parameters: %s', json.dumps(describe(params)))

    if not parallel:
        return _single_process(bases, params, suffix, source, min_conf, smplx_model, smplx_joints, smplx_topic,
                               smplx_backlog, max_backlog, sub, pub_kind, pub, opts)

    pipe = Pipeline(bases, params, suffix, source, min_conf, output=False, body_model=smplx_model)
    ctx = mp.get_context('spawn')
    frames, steps = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=_decoder_main, name='bevibe-decoder', daemon=True,
                         args=(sub, bases, suffix, source, min_conf, frames, max_backlog, level, opts)),
             ctx.Process(target=_output_main, name='bevibe-output', daemon=True,
                         args=(pub_kind, pub, smplx_model, smplx_joints, smplx_topic, steps, smplx_backlog,
                               max_backlog, level))]
    for p in procs:
        p.start()

    def stop(signum, frame):  # stop the children with us (SIGTERM from Kubernetes / the bench, Ctrl-C)
        for p in procs:
            p.terminate()
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info('processes: decoder %d, aggregator %d, output %d', procs[0].pid, os.getpid(), procs[1].pid)

    n_in = n_steps = n_drop = 0
    t_report = time.time()
    while True:
        try:
            first = frames.get(timeout=5)
        except queue.Empty:
            first = None
        dead = [p for p in procs if not p.is_alive()]
        if dead:
            log.fatal('process %s died (exit code %s)', dead[0].name, dead[0].exitcode)
            for p in procs:
                p.terminate()
            return 1
        if first is not None:
            items, dropped = _drain(frames, first, max_backlog, _decoded_key)
            n_drop += dropped
            for kind, obj in items:
                try:
                    if kind == 'centers':
                        pipe.agg.centers = obj
                        continue
                    n_in += 1
                    step = pipe.step_frame(obj)
                except Exception:
                    log.exception('frame skipped')
                    continue
                if step is not None:
                    n_steps += 1
                    steps.put(step)
        if time.time() - t_report > 10:
            log.info('in %d frames, %d steps, queue %d, late-dropped %d, tracks %d', n_in, n_steps, frames.qsize(),
                     n_drop, len(pipe.agg.tracks))
            t_report = time.time()


def _single_process(bases, params, suffix, source, min_conf, smplx_model, smplx_joints, smplx_topic, smplx_backlog,
                    max_backlog, sub, pub_kind, pub, opts):
    pipe = Pipeline(bases, params, suffix, source, min_conf, smplx_model=smplx_model,
                    smplx_params=SmplxParams(joints=smplx_joints))
    clock = _clock(opts)
    shown = {}
    publisher = _publisher(pub_kind, pub)
    inbox = queue.Queue(maxsize=20000)
    _start_mqtt(sub, pipe.topics(), inbox)
    n_in = n_out = n_skip = n_drop = 0
    t_report = time.time()
    while True:
        items, dropped = _drain(inbox, inbox.get(), max_backlog, _raw_key)
        n_drop += dropped
        for topic, payload, arrival in items:
            n_in += 1
            # messages, not steps, wait here: ~10 per step with 5 cameras
            fit = bool(smplx_model) and inbox.qsize() <= 10 * smplx_backlog
            try:
                out = pipe.feed(topic, payload, smplx=fit, clock=clock, arrival_ms=arrival)
            except Exception:
                log.exception('message on %s skipped', topic)
                continue
            if out is not None:
                n_out += 1
                n_skip += int(bool(smplx_model) and not fit)
                _publish(publisher, out, n_out, smplx_model, smplx_topic)
        shown = _report_clock(clock, shown)
        if time.time() - t_report > 10:
            log.info('in %d msgs, out %d msgs, queue %d, late-dropped %d, tracks %d%s', n_in, n_out, inbox.qsize(),
                     n_drop, len(pipe.agg.tracks), ', SMPL-X skipped %d steps' % n_skip if smplx_model else '')
            t_report = time.time()


if __name__ == '__main__':
    sys.exit(main())
