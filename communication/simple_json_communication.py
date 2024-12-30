"""

"""

import os
import json
import numpy as np
from util import Log
from util import time_ns
from util.constant import *

log = Log(__name__, enable_console=True, enable_file=False)

KNOWN_CAMERA_POSITIONS = {
    # "befine/jetsonzed05": [6.95192622706614, -0.307240670798729, 3.12092876437291],
    # "befine/jetsonzed07": [0.15295255126497, -3.84592431248964, 2.95945473578165],
    # "befine/jetsonzed08": [4.54271195022572, -4.68008583158485, 3.18311133727264],
    # "befine/jetsonzed09": [8.42896079710467, -4.56405844269265, 3.09719037563036]
    # "befine/jetsonzed05": [6.749, 0.01, 3.016],
    # "befine/jetsonzed06": [6.749, 0.01, 3.016],
    # "befine/jetsonzed07": [-0.352, -3.514, 3.342],
    # "befine/jetsonzed08": [4.488, -4.7138539119511, 3.01338684304261],
    # "befine/jetsonzed09": [8.30189392991714, -4.38010161040754, 2.97858653340457]
    "befine/jetsonzed05": [6.85693131461721, -0.16168254420088, 3.14243570469336],
    "befine/jetsonzed06": [3.78693704621970, 0.13764497148786, 3.04722932307978],
    "befine/jetsonzed07": [0.27765, -3.6523, 3.1109],
    "befine/jetsonzed08": [4.42558361466971,-4.74630257297517,3.05520001610855],
    "befine/jetsonzed09": [8.29699236830761,-4.44405131403057,3.13516779540874]
}


class BasicJsonCommunication:
    def __init__(self, topics, files, analysis=True):
        self.topics = {}
        self.camera_positions = {}
        self.queues = []
        self.received_pdus = []
        for i, (t, _) in enumerate(topics):
            log.i(f"Loading definition for topic {t}")
            self.topics[t] = i
            if t in KNOWN_CAMERA_POSITIONS:
                self.camera_positions[t] = KNOWN_CAMERA_POSITIONS[t]
            self.queues.append([])
            self.received_pdus.append(0)

        self.filenames = []
        for i, f in enumerate(files):
            log.i(f"Reading file: {f}")
            with open(f, 'r') as fd:
                j = json.load(fd)
            self.filenames.append(f)
            self.queues[i] = j
            self.received_pdus[i] = len([e for e in j if KEY_MESSAGE in e])
        
        self.analysis = analysis
        self.last_msg_timestamp = -1

    def start(self):
        self.last_msg_timestamp = min([q[0][KEY_MESSAGE] for q in self.queues if len(q) > 0])

    def get_skeletons_interval(self, time, error):
        ret = dict()
        topics = [k for k in self.topics.keys()]
        for q_i, q in enumerate(self.queues):
            if(len(q) > 0):
                data = q.pop(0)
                # data = data["continuousState"]
                # ret = [{
                #     "data": data,
                #     "filename": self.filenames[q_i]
                # }]
                # print(self.queues[0])
                ret[(topics[q_i], q_i)]= [data]
                # ret = data
        return ret

    def get_skeletons_interval_timestamp(self, time, error):
        ret = dict()
        # min_ts = min([q[0][KEY_MESSAGE] for q in self.queues if len(q) > 0])
        if np.all(np.array([len(q) for q in self.queues]) == 0):
            return ret
        min_ts = min([q[0][KEY_MESSAGE] for q in self.queues if len(q) > 0])
        topics = [k for k in self.topics.keys()]
        for q_i, q in enumerate(self.queues):
            if(len(q) > 0) and q[0][KEY_MESSAGE] == min_ts:
                data = q.pop(0)
                ret[(topics[q_i], q_i)]= [data]
        return ret

    def get_first_timestamps(self):
        return [q[0][KEY_MESSAGE] for q in self.queues if q and KEY_MESSAGE in q[0]]

    def publish_info(self):
        return ""
