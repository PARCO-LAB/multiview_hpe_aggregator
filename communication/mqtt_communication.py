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
import threading

log = Log(__name__, enable_console=True, enable_file=False)

KNOWN_CAMERA_POSITIONS = {
    "befine/jetsonzed03": [17.0701447991371,-4.25009758735774,3.14751214518141],
    "befine/jetsonzed04": [17.157,-1.89673322468493,3.15085931843334],
    # "befine/jetsonzed06": [6.749,0.01,3.016],
    # "befine/jetsonzed05": [3.639,-0.045,3.08895724423956],
    # "befine/jetsonzed07": [-0.352,-3.514,3.342],
    # "befine/jetsonzed08": [4.488,-4.7138539119511,3.01338684304261],
    # "befine/jetsonzed09": [8.30189392991714,-4.38010161040754,2.97858653340457]
    "befine/jetsonzed05": [6.85693131461721, -0.16168254420088, 3.14243570469336],
    "befine/jetsonzed06": [3.78693704621970, 0.13764497148786, 3.04722932307978],
    "befine/jetsonzed07": [0.27765, -3.6523, 3.1109],
    "befine/jetsonzed08": [4.42558361466971,-4.74630257297517,3.05520001610855],
    "befine/jetsonzed09": [8.29699236830761,-4.44405131403057,3.13516779540874]
}

# Kept for older callers and the historical bench revisions. New callers should
# configure topic_suffix explicitly through [SUBSCRIBE-COMMUNICATION].
ENABLE_PATCH_FOR_ICE = False

class MqttCommunication:
    def __init__(self, topics, uri, port=1883, auth=None, client_id="", username="", password="", publish_topic="", analysis=False, log_lvl=logging.DEBUG,
                 protocol=None, sasl_mechanism=None, topic_suffix=None): # these last two line to be adherent with KAFKA
        log.set_level(log_lvl)
        self.fn_onmessage = None
        self.topic_suffix = ("/3d" if ENABLE_PATCH_FOR_ICE else "") if topic_suffix is None else topic_suffix
        
        self.mqttc = mqtt.Client(client_id)
        self.mqttc.on_message = self.on_message
        self.mqttc.on_connect = self.on_connect
        self.mqttc.on_publish = self.on_publish
        self.mqttc.on_subscribe = self.on_subscribe
        self.mqttc.on_log = self.on_log
        self.mqttc.username_pw_set(username=username, password=password)
        
        self.subscribe_topics = [
            (t[0] + self.topic_suffix, t[1])
            for t in topics
        ] if topics is not None else None
        self.mqttc.connect(uri, port)
        self.publish_topic = publish_topic

        self.topics: Dict[str, int] = {}
        self.topics_from_idx: Dict[int, str] = {}
        self.camera_positions = {} # by subscribed topic: from the meta message of the edge node, or known beforehand
        self.camera_calibrations = {} # by subscribed topic: (extrinsics camera -> world, K), from the meta message
        self.meta_topics = {}
        self.prev_times = []
        self.queues = []
        self.received_pdus = []
        for i, (t_old, _) in enumerate(topics or []):
            topic_to_connect = t_old + self.topic_suffix
            t = topic_to_connect
            self.topics[t] = i
            self.topics_from_idx[i] = t
            position = KNOWN_CAMERA_POSITIONS.get(t, KNOWN_CAMERA_POSITIONS.get(t_old))
            if position is not None:
                self.camera_positions[t] = position
            # retained message of the edge nodes with format=both or smplx, also when t comes from the 2.5D republisher
            for meta in (t + "/meta", t_old + "/3d/meta"):
                self.meta_topics[meta] = t
            self.prev_times.append(time_ns())
            self.queues.append([])
            self.received_pdus.append(0)

        self.last_msg_timestamp = -1
        self.last_max_msg_timestamp = -1
        self.last_latency = -1

        self.analysis = analysis

        self.core = None
        self.options_topic = None
        self.config_path = None

        self.event = threading.Event()
        self.queue_lock = threading.Lock()

    def set_config_options(self, core, t, default_config_path=None):
        self.mqttc.subscribe(t)
        self.core = core
        self.options_topic = t
        self.config_path = default_config_path

        if default_config_path:
            with open(default_config_path) as fd:
                data = json.load(fd)
            self.core.set_options(data)

    def publish_with_topic(self, topic, msg, qos=0, retain=False):
        if msg is None:
            _ = self.mqttc.publish(topic, None, qos, retain)
        else:
            _ = self.mqttc.publish(topic, json.dumps(msg), qos, retain)

    def publish(self, msg):
        _ = self.mqttc.publish(self.publish_topic, json.dumps(msg))

    def publish_info(self):
        return self.publish_topic

    def start(self):
        self.mqttc.loop_start()

    def get_skeletons_interval(self, time, error) -> Queues:
        ret = dict()
        with self.queue_lock:
            for i, q in enumerate(self.queues):
                queue_name = self.topics_from_idx[i]
                q_ret = [message for message in q if KEY_MESSAGE in message]
                if q_ret:
                    # pick only the last message, we assume it is sorted by timestamp!
                    ret[(queue_name,i)] = [q_ret[-1]]
                    # delete all the messages read!
                    del q[:q.index(q_ret[-1]) + 1]
        return ret

    def get_skeletons_interval_timestamp(self, time, error) -> Queues:
        """Latest message of every camera queue, older ones dropped (the live behaviour of production v6).

        BasicJsonCommunication pops only the queue heads whose timestamp equals the earliest one: that works for the
        offline Panoptic files, which are resampled on a common clock. Live edge nodes are not aligned to the
        millisecond, so an exact match would hand the aggregator one camera per step (single-view fusion, a fraction
        of the people detected) and let the queues grow when the aggregator is slower than real time."""
        ret = dict()
        with self.queue_lock:
            for i, q in enumerate(self.queues):
                msgs = [m for m in q if KEY_MESSAGE in m]
                if msgs:
                    ret[(self.topics_from_idx[i], i)] = [msgs[-1]]
                    del q[:q.index(msgs[-1]) + 1]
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
            self.mqttc.subscribe(self.subscribe_topics + [(t, 1) for t in self.meta_topics])

    def on_message(self, mqttc, obj, msg):
        log.d("Message received: {}".format(msg))
        if(self.fn_onmessage is not None):
            self.fn_onmessage(mqttc, obj, msg)
            return
        
        topic = msg.topic
        if topic in self.meta_topics:
            self.on_meta(self.meta_topics[topic], msg.payload)
            return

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
            with self.queue_lock:
                self.queues[topic_idx].append(m_in)
                self.received_pdus[topic_idx] += 1

            latency = (t - self.prev_times[topic_idx]) * 1e-6
            self.last_latency = latency
            self.last_msg_timestamp = m_in[KEY_MESSAGE]
            self.last_max_msg_timestamp = max(self.last_max_msg_timestamp, self.last_msg_timestamp)
            self.event.set()

            self.prev_times[topic_idx] = time_ns()
        else:
            log.w("on_message from topic not recognized: {}".format(topic))

    def on_meta(self, topic, payload):
        """Position and calibration of the camera, from the extrinsics (camera -> world) and the K that its edge node
        publishes at start-up."""
        try:
            meta = json.loads(payload)
            if meta.get("frame", "world") != "world" or meta.get("extrinsics") is None:
                return
            extrinsics = np.array(meta["extrinsics"], dtype=float)
            position = extrinsics[:3, 3]
            K = np.array((meta.get("camera") or {}).get("K") or np.full((3, 3), np.nan), dtype=float)
        except (ValueError, TypeError, IndexError, AttributeError):
            log.w("Meta message of {} not valid".format(topic))
            return
        if position.shape == (3,) and np.all(np.isfinite(position)):
            self.camera_positions[topic] = position.tolist()
            if K.shape == (3, 3) and np.all(np.isfinite(K)) and np.all(np.isfinite(extrinsics)):
                self.camera_calibrations[topic] = (extrinsics, K)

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
