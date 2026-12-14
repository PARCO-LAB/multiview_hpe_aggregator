"""Replays per-camera edge node recordings to MQTT at their original pace, as the edge nodes would publish them, and
records what the aggregator publishes.

Each argument is topic=file. A file holding a JSON list (old-format continuousState messages, or format v1 frame
messages of <topic>/smplx; timestamps in ms) is streamed, all files merged by timestamp. A file holding one JSON
object (the <topic>/meta message) is published once, retained, before the stream, as the edge node does at start-up.
Files may be gzipped (.gz).

    python replay.py --port 18831 --out agg.jsonl --record-topic befine/aggregated \
        befine/nx4/3d=bench/vicon/data/nx4_s0_lift_new.json befine/nx4/3d/smplx=bench/vicon/data/nx4_s0_lift_smplx.json \
        befine/nx4/3d/meta=bench/vicon/data/nx4_meta.json ...

--skew befine/nx5/=3000 publishes nx5 with its timestamps 3 s ahead (an edge node with its clock off).
"""
import argparse
import gzip
import json
import time

import paho.mqtt.client as mqtt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs', nargs='+', help='topic=file.json')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=1883)
    ap.add_argument('--record-topic', default='befine/aggregated')
    ap.add_argument('--out', required=True)
    ap.add_argument('--tail', type=float, default=3.0, help='seconds to keep recording after the last message')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--skew', action='append', default=[], metavar='PREFIX=MS',
                    help='simulates an edge node whose clock is off: the messages of the topics starting with PREFIX '
                         'are published at their usual time but with timestamps shifted by MS (e.g. befine/k7/=3000)')
    args = ap.parse_args()
    skews = [(p, float(v)) for p, v in (s.rsplit('=', 1) for s in args.skew)]

    msgs, retained = [], []
    for pair in args.pairs:
        topic, path = pair.split('=', 1)
        data = json.load(gzip.open(path, 'rt') if path.endswith('.gz') else open(path))
        if isinstance(data, dict):
            retained.append((topic, data))
            continue
        for m in data:
            msgs.append((float(m['timestamp']), topic, m))
    msgs.sort(key=lambda x: x[0])

    out = open(args.out, 'w')
    received = [0]

    def on_message(client, userdata, msg):
        out.write(json.dumps({'rx_ms': time.time() * 1000, 'msg': json.loads(msg.payload)}) + '\n')
        received[0] += 1

    rec = mqtt.Client(client_id='replay-recorder')
    rec.on_message = on_message
    rec.connect(args.host, args.port)
    rec.subscribe(args.record_topic, 0)
    rec.loop_start()
    pub = mqtt.Client(client_id='replay-publisher')
    pub.connect(args.host, args.port)
    pub.loop_start()
    for topic, m in retained:
        pub.publish(topic, json.dumps(m), qos=1, retain=True)
    time.sleep(1.0)

    t0_data, t0_wall = msgs[0][0], time.time()
    for ts, topic, m in msgs:
        delay = (ts - t0_data) / 1000.0 / args.speed - (time.time() - t0_wall)
        if delay > 0:
            time.sleep(delay)
        m = dict(m)
        m.setdefault('timestamp_pub', m['timestamp'])
        for prefix, ms in skews:
            if topic.startswith(prefix):
                m['timestamp'] += ms
                m['timestamp_pub'] += ms
        pub.publish(topic, json.dumps(m), qos=0)
    time.sleep(args.tail)
    pub.loop_stop()
    rec.loop_stop()
    out.close()
    print('published %d messages over %.1f s, recorded %d aggregator messages -> %s'
          % (len(msgs), (msgs[-1][0] - t0_data) / 1000.0, received[0], args.out))


if __name__ == '__main__':
    main()
