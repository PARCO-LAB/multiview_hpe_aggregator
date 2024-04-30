"""

"""

import os
import json

from util import Log
from util import time_ns
from util.constant import *

log = Log(__name__, enable_console=True, enable_file=False)

KNOWN_CAMERA_POSITIONS = {
    # "befine/jetsonzed05": [6.95192622706614, -0.307240670798729, 3.12092876437291],
    # "befine/jetsonzed07": [0.15295255126497, -3.84592431248964, 2.95945473578165],
    # "befine/jetsonzed08": [4.54271195022572, -4.68008583158485, 3.18311133727264],
    # "befine/jetsonzed09": [8.42896079710467, -4.56405844269265, 3.09719037563036]
    "befine/jetsonzed05": [6.85693131461721, -0.16168254420088, 3.14243570469336],
    "befine/jetsonzed06": [3.78693704621970, 0.13764497148786, 3.04722932307978],
    "befine/jetsonzed07": [0.27765, -3.6523, 3.1109],
    "befine/jetsonzed08": [4.42558361466971,-4.74630257297517,3.05520001610855],
    "befine/jetsonzed09": [8.29699236830761,-4.44405131403057,3.13516779540874]
}


class JsonCommunication:
    def __init__(self, topics, files, analysis=True):
        self.topics = {}
        self.camera_positions = {}
        self.queues = []
        self.received_pdus = []
        for i, (t, _) in enumerate(topics):
            self.topics[t] = i
            if t in KNOWN_CAMERA_POSITIONS:
                self.camera_positions[t] = KNOWN_CAMERA_POSITIONS[t]
            self.queues.append([])
            self.received_pdus.append(0)

        self.filenames = []
        for i, f in enumerate(files):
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
        ret = []
        for q_i, q in enumerate(self.queues):
            q_ret = [{"data": i, "filename": self.filenames[q_i]} for i in q
                     if KEY_MESSAGE in i and time - error <= i[KEY_MESSAGE] <= time + error]
            if q_ret:
                discarded_amount = (q.index(q_ret[-1]["data"]) + 1) - len(q_ret)
                if discarded_amount > 0:
                    timestamp_discarded = [e[KEY_MESSAGE] for e in q[:discarded_amount]]
                    log.w("Frames discarded {} from queue of topic {}".format(timestamp_discarded, list(self.topics.keys())[q_i]))
                ret.extend(q_ret)
                del q[:q.index(q_ret[-1]["data"]) + 1]
        return ret

    def get_first_timestamps(self):
        return [q[0][KEY_MESSAGE] for q in self.queues if q and KEY_MESSAGE in q[0]]

    def publish_info(self):
        return ""
