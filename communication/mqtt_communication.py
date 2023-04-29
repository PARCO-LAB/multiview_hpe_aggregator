"""

"""

import os
import json
import paho.mqtt.client as mqtt
import logging
import numpy as np

from util import Log
from util import time_ns
from util.constant import *
from util.ctyping import *
from skeleton import Skeleton

log = Log(__name__, enable_console=True, enable_file=False)

# FILE_STATS_NET_FPS = os.path.join(RESULTS_FOLDER, "network_fps.csv")
# FILE_STATS_NET_LATENCY = os.path.join(RESULTS_FOLDER, "network_latency.csv")

KNOWN_CAMERA_POSITIONS = {
    "befine/jetsonzed03": [17.0701447991371,-4.25009758735774,3.14751214518141],
    "befine/jetsonzed04": [17.157,-1.89673322468493,3.15085931843334],
    "befine/jetsonzed06": [6.749,0.01,3.016],
    "befine/jetsonzed05": [3.639,-0.045,3.08895724423956],
    "befine/jetsonzed07": [-0.352,-3.514,3.342],
    "befine/jetsonzed08": [4.488,-4.7138539119511,3.01338684304261],
    "befine/jetsonzed09": [8.30189392991714,-4.38010161040754,2.97858653340457]
}

KUKA_COORD = {"from": [6.85, -2.4, 0.0], "to": [7.9, -1.4, 2.0]}

class MqttCommunication:
    def __init__(self, topics, uri, port=1883, auth=None, client_id="", username="", password="", publish_topic="", analysis=False, log_lvl=logging.DEBUG,
                 protocol=None, sasl_mechanism=None): # these last two line to be adherent with KAFKA
        log.set_level(log_lvl)
        self.fn_onmessage = None
        
        self.mqttc = mqtt.Client(client_id)
        self.mqttc.on_message = self.on_message
        self.mqttc.on_connect = self.on_connect
        self.mqttc.on_publish = self.on_publish
        self.mqttc.on_subscribe = self.on_subscribe
        self.mqttc.on_log = self.on_log
        self.mqttc.username_pw_set(username=username, password=password)
        self.subscribe_topics = topics
        self.mqttc.connect(uri, port)
        self.publish_topic = publish_topic

        self.topics: Dict[str, int] = {}
        self.topics_from_idx: Dict[int, str] = {}
        self.camera_positions = {}
        self.prev_times = []
        self.queues = []
        self.received_pdus = []
        for i, (t, _) in enumerate(topics or []):
            self.topics[t] = i
            self.topics_from_idx[i] = t
            if t in KNOWN_CAMERA_POSITIONS:
                self.camera_positions[t] = KNOWN_CAMERA_POSITIONS[t]
            self.prev_times.append(time_ns())
            self.queues.append([])
            self.received_pdus.append(0)

        self.last_msg_timestamp = -1
        self.last_latency = -1

        self.analysis = analysis

        self.core = None
        self.options_topic = None
        self.config_path = None

    def set_config_options(self, core, t, default_config_path=None):
        self.mqttc.subscribe(t)
        self.core = core
        self.options_topic = t
        self.config_path = default_config_path

        if default_config_path:
            with open(default_config_path) as fd:
                data = json.load(fd)
            self.core.set_options(data)

    def publish_with_topic(self, topic, msg):
        _ = self.mqttc.publish(topic, json.dumps(msg))

    def publish(self, msg):
        _ = self.mqttc.publish(self.publish_topic, json.dumps(msg))

    def publish_info(self):
        return self.publish_topic

    def start(self):
        self.mqttc.loop_start()

    def get_skeletons_interval(self, time, error) -> Queues:
        ret = dict()
        for i, q in enumerate(self.queues):
            queue_name = self.topics_from_idx[i]
            q_ret = [i for i in q
                     if KEY_MESSAGE in i and time - error <= i[KEY_MESSAGE] <= time + error]
            if q_ret:
                ret[queue_name] = q_ret
                del q[:q.index(q_ret[-1]) + 1]
        return ret

    def get_first_timestamps(self):
        # first timestamp of all queues
        return [q[0][KEY_MESSAGE] for q in self.queues if q and KEY_MESSAGE in q[0]]

    def get_last_timestamps(self):
        # last timestamp of all queues
        return [q[-1][KEY_MESSAGE] for q in self.queues if q and KEY_MESSAGE in q[-1]]

    def on_connect(self, mqttc, obj, flags, rc):
        log.d("on_connect: {}".format(rc))
        if self.subscribe_topics:
            self.mqttc.subscribe(self.subscribe_topics)

    def in_kuka(self, data, center):
        return False
        tot_count = 0
        count_in = 0
        for kp in data: 
            if not np.isnan(kp).any():
                if KUKA_COORD["from"][0] < kp[0] < KUKA_COORD["to"][0] \
                    and KUKA_COORD["from"][1] < kp[1] < KUKA_COORD["to"][1] \
                    and KUKA_COORD["from"][2] < kp[2] < KUKA_COORD["to"][2]:
                    count_in += 1
                tot_count += 1
        return (count_in / tot_count) > 0.65 if tot_count > 0 else False

    def on_message(self, mqttc, obj, msg):
        if(self.fn_onmessage is not None):
            self.fn_onmessage(mqttc, obj, msg)
            return
        
        topic = msg.topic

        # Decode message
        t = time_ns()
        m_decode = str(msg.payload)
        m_decode = m_decode[2: len(m_decode) - 1]
        m_in = json.loads(m_decode)
        if not m_in or m_in is None or KEY_MESSAGE not in m_in or KEY_PUBLISH not in m_in: 
            log.w("None received from topic {}".format(m_in))
            return

        if topic == self.options_topic and self.core is not None:
            log.i("on_message from topic {}: {};".format(topic, m_in))
            self.core.set_options(m_in, self.config_path)

            # TODO: manage options on camera configuration here

            return
        
        if topic in self.topics:
            topic_idx = self.topics[topic]

            skeletons_np = Skeleton.to_np(self.get_skeletons([m_in]))

            skeletons_filtered = []
            for skeleton in skeletons_np:
                center = Skeleton.center(skeleton)

                if self.in_kuka(skeleton, center):
                    continue

                dist = Skeleton.dist(center, KNOWN_CAMERA_POSITIONS[topic])

                if dist > 8.0: 
                    continue

                if dist > 6.0 and topic == "befine/jetsonzed07": 
                    continue

                skeletons_filtered.append(skeleton.tolist())
            
            m_in[KEY_SKELETON] = skeletons_filtered
            self.queues[topic_idx].append(m_in)
            self.received_pdus[topic_idx] += 1

            latency = (t - self.prev_times[topic_idx]) * 1e-6
            self.last_latency = latency
            self.last_msg_timestamp = m_in[KEY_MESSAGE]
            self.prev_times[topic_idx] = time_ns()
        else:
            log.w("on_message from topic not recognized: {}".format(topic))

    def on_publish(self, mqttc, obj, mid):
        log.d("on_publish: {}".format(mid))

    def on_subscribe(self, mqttc, obj, mid, granted_qos):
        log.d("on_subscribe: {} {}".format(mid, granted_qos))

    def on_log(self, mqttc, obj, level, string):
        log.d("on_log: {}".format(string))

    def get_skeletons(self, data):
        list_of_skeletons = [skeleton for i in data if KEY_SKELETON in i for skeleton in i[KEY_SKELETON]]
        filtered_list_of_skeletons = [[coords if coords and None not in coords else [] for coords in skeleton]
                                      for skeleton in list_of_skeletons if skeleton]
        return filtered_list_of_skeletons
