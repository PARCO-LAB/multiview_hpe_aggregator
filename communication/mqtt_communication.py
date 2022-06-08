"""

"""

import os
import json
import paho.mqtt.client as mqtt

from util import Log
from util import time_ns
from util.constant import *

log = Log(__name__, enable_console=True, enable_file=False)

FILE_STATS_NET_FPS = os.path.join(RESULTS_FOLDER, "network_fps.csv")
FILE_STATS_NET_LATENCY = os.path.join(RESULTS_FOLDER, "network_latency.csv")


class MqttCommunication:
    def __init__(self, topics, uri, port=1883, client_id="", username="", password="", publish_topic="", analysis=True):
        self.mqttc = mqtt.Client(client_id)
        self.mqttc.on_message = self.on_message
        self.mqttc.on_connect = self.on_connect
        self.mqttc.on_publish = self.on_publish
        self.mqttc.on_subscribe = self.on_subscribe
        self.mqttc.on_log = self.on_log
        self.mqttc.username_pw_set(username=username, password=password)
        self.mqttc.connect(uri, port)
        if topics:
            self.mqttc.subscribe(topics)
        self.publish_topic = publish_topic

        self.topics = {}
        self.prev_times = []
        self.queues = []
        self.received_pdus = []
        for i, (t, _) in enumerate(topics or []):
            self.topics[t] = i
            self.prev_times.append(time_ns())
            self.queues.append([])
            self.received_pdus.append(0)

        self.last_msg_timestamp = -1
        self.last_latency = -1

        self.analysis = analysis
        if self.analysis:
            open(FILE_STATS_NET_LATENCY, "w").close()
            open(FILE_STATS_NET_FPS, "w").close()

    def publish(self, msg):
        _ = self.mqttc.publish(self.publish_topic, json.dumps(msg))

    def publish_info(self):
        return self.publish_topic

    def start(self):
        self.mqttc.loop_start()

    def get_skeletons_interval(self, time, error):
        ret = []
        for q in self.queues:
            q_ret = [i for i in q
                     if KEY_MESSAGE in i and time - error <= i[KEY_MESSAGE] <= time + error]
            if q_ret:
                ret.extend(q_ret)
                del q[:q.index(q_ret[-1]) + 1]
        return ret

    def get_first_timestamps(self):
        return [q[0][KEY_MESSAGE] for q in self.queues if q and KEY_MESSAGE in q[0]]

    def get_last_timestamps(self):
        return [q[-1][KEY_MESSAGE] for q in self.queues if q and KEY_MESSAGE in q[-1]]

    def on_connect(self, mqttc, obj, flags, rc):
        log.d("on_connect: {}".format(rc))

    def on_message(self, mqttc, obj, msg):
        topic = msg.topic

        # Decode message
        t = time_ns()
        m_decode = str(msg.payload)
        m_decode = m_decode[2: len(m_decode) - 1]
        m_in = json.loads(m_decode)
        if not m_in or m_in is None or KEY_MESSAGE not in m_in or KEY_PUBLISH not in m_in: 
            log.w("None received from topic {}".format(m_in))
            return
        
        self.last_msg_timestamp = m_in[KEY_MESSAGE]
        if topic in self.topics:
            topic_idx = self.topics[topic]
            self.queues[topic_idx].append(m_in)
            self.received_pdus[topic_idx] += 1

            latency = (t - self.prev_times[topic_idx]) * 1e-6
            self.last_latency = latency
            fps = 1e9 / (t - (m_in[KEY_PUBLISH] * 1e6))
            log.i("on_message from topic {} - net_inter_latency: {} ms; net_fps: {};".format(topic, latency, fps))
            log.i("on_message from topic {} - timestamp: {} ms;".format(topic, m_in[KEY_MESSAGE]))
            if self.analysis:
                f = open(FILE_STATS_NET_LATENCY, "a")
                f.write("{}\n".format(latency))
                f.close()
                f = open(FILE_STATS_NET_FPS, "a")
                f.write("{}\n".format(fps))
                f.close()
            self.prev_times[topic_idx] = time_ns()
        else:
            log.w("on_message from topic not recognized: {}".format(topic))

    def on_publish(self, mqttc, obj, mid):
        log.d("on_publish: {}".format(mid))

    def on_subscribe(self, mqttc, obj, mid, granted_qos):
        log.d("on_subscribe: {} {}".format(mid, granted_qos))

    def on_log(self, mqttc, obj, level, string):
        log.d("on_log: {}".format(string))
