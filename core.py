"""

"""

import warnings
warnings.filterwarnings("ignore")

import time
import os
import json
import numpy as np
import logging

from communication import JsonCommunication
from skeleton import Skeleton
from fusion import SpatialFusion, TemporalFusion
from util import Log, time_ns
from util import GracefulKiller
from util import KEY_MESSAGE, KEY_SKELETON, RESULTS_FOLDER, KEY_FRAME_ID
from util.ctyping import *
import math

log = Log(__name__, enable_console=True, enable_file=False)

FILE_STATS_OUT_FPS = os.path.join(RESULTS_FOLDER, "aggregation_fps.csv")
FILE_STATS_NET_LOSS = os.path.join(RESULTS_FOLDER, "net_loss.csv")
FILE_STATS_OUT_DATA = os.path.join(RESULTS_FOLDER, "data.json")

if not os.path.exists(RESULTS_FOLDER):
    os.mkdir(RESULTS_FOLDER)

# these values (for now hardcoded) describe volume in which camera operates.
# format: [xc yc zc xs ys zs], where *c is center, *s is scale
# so, a row [1 2 3 4 5 6] is a box of x length = 4, y length = 5, z length = 6
# centered at point (1,2,3) (in x,y,z)
VALID_BOXES = {
    "befine/jetsonzed03": [17.020144799137,-4.52009758735773,2,12.5,4.5,4.5],
    "befine/jetsonzed04": [17.157,-1.42673322468492,2,12.5,3.5,4.5],
    "befine/jetsonzed06": [6.749,-0.8,2,3.4,2.8,4.5],
    "befine/jetsonzed05": [3.90899999999999,-1.835,2,4.7,3.5,4.5],
    "befine/jetsonzed07": [1.438,-3.544,2,5.99999999999999,5.19999999999999,4.5],
    "befine/jetsonzed08": [4.488,-3.4138539119511,2,3.1,2.9,4.5],
    "befine/jetsonzed09": [7.69189392991713,-4.38010161040754,2,4.3,4.1,4.5]
}

class Aggregator:
    def __init__(self, subscriber, step=None, window=None, single_person=False, publisher=None, debug=True, log_lvl=logging.DEBUG):
        self.subscriber = subscriber
        self.publisher = publisher
        self.step = step or 60.0
        self.e = (window or self.step) * 0.5
        self.debug = debug
        self.data = []
        self.fusion = TemporalFusion()
        self.aggregated_pdu = 0
        self.single_person = single_person

        if self.debug:
            open(FILE_STATS_OUT_FPS, "w").close()

        log.set_level(log_lvl)
        self.options = None

    def set_options(self, options, config_path=None):
        # TODO: check options format
        self.options = options
        if config_path: 
            with open(config_path, "w") as fd:
                json.dump(self.options, fd)
        # TODO: manage options for core operations

    def loop(self, simulate=True):
        while self.subscriber.last_msg_timestamp == -1:
            time.sleep(0.5)
        curr_time = self.subscriber.last_msg_timestamp

        exit_i = 0
        killer = GracefulKiller()
        while not killer.kill_now:
            try: 
                t = time_ns() 
                subscriber_data = self.subscriber.get_skeletons_interval(curr_time, self.e)
                # subscriber_data is a dict with association topic:skeletons[]
                curr_time_data = subscriber_data

                # self.aggregated_pdu += len(curr_time_data)
                self.aggregated_pdu += sum([len(curr_time_data[q]) for q in curr_time_data])
                timestamps = self.get_timestamps(curr_time_data)
                frame_ids = self.get_frame_ids(curr_time_data)
                skeletons = self.get_skeletons(curr_time_data)
                log.i("==== {} frames ==== : Aggregation time step {} extracted: {}".format(
                    len(timestamps), curr_time, timestamps))

                # Manage empty skeletons
                if not timestamps or not skeletons or len(skeletons) == 0:
                    log.d("Found empty timestamps ({}) or empty skeletons ({})".format(timestamps, skeletons))
                    curr_data = {KEY_MESSAGE: curr_time, "con": [], "frame_ids": frame_ids}
                    if self.publisher:
                        log.d("Publish data in {}".format(self.publisher.publish_info()))
                        self.publisher.publish(curr_data)

                    next_timestamps = self.subscriber.get_first_timestamps()
                    next_timestamps = [t for t in next_timestamps if t >= curr_time]
                    if len(next_timestamps) > 0:
                        curr_time = min(next_timestamps) + self.e
                    else:
                        if simulate:
                            time_to_sleep = max(5, self.step - ((time_ns() - t) * 1e-6))
                            log.d("Sleep for {} ms".format(time_to_sleep))
                            time.sleep(time_to_sleep / 1000.0)
                    
                    if self.debug:
                        if exit_i > int(10 * 1000 / self.step):
                            log.w("Exit for amount of empty frames > {}".format(int(10 * 1000 / self.step))) 
                            break
                        exit_i += 1
                    continue
                
                if self.debug:
                    curr_time = max(timestamps) + self.e + 1
                else:
                    curr_times = self.subscriber.get_last_timestamps()
                    if len(curr_times) > 0:
                        curr_time = min(curr_times)
                    else:
                        curr_time = max(timestamps) + self.e + 1
                    self.step = self.subscriber.last_latency
                
                skeletons_np = Skeleton.to_np(skeletons)
                camera_positions = np.array(list(self.subscriber.camera_positions.values()))
                if self.single_person:
                    fusion = [Skeleton.fusion(skeletons_np).tolist()]
                else:
                    try:
                        c, spatial_fusion = SpatialFusion.run(skeletons_np, camera_positions, mode='dbscan')
                    except Exception as e:
                        raise e
                    temporal_fusion = self.fusion.run(spatial_fusion).get_history()
                    fusion = temporal_fusion

                curr_data = {KEY_MESSAGE: max(timestamps), "con": fusion, "frame_ids": frame_ids}
                if self.debug:
                    self.data.append({"aggregation": curr_data, "maeve": subscriber_data})
                if self.publisher:
                    log.d("Publish data in {}".format(self.publisher.publish_info()))
                    self.publisher.publish(curr_data)

                fps = 1e9 / (time_ns() - t)
                log.i("Aggregation time step {} - fps: {};".format(curr_time, fps))
                exit_i = 0
                if simulate:
                    time_to_sleep = max(5, self.step - ((time_ns() - t) * 1e-6))
                    log.d("Sleep for {} ms".format(time_to_sleep))
                    time.sleep(time_to_sleep / 1000.0)
            except Exception as e:
                # log the error, but continue to process
                log.e(e)
                continue

    def get_timestamps(self, data: Dict[str, List[Message]]) -> List[float]:
        # flatten the timestamp of all queues into an array
        return [message[KEY_MESSAGE] 
                    for queue_name in data
                    for message in data[queue_name]
                    if KEY_MESSAGE in message]

    def get_frame_ids(self, data: Dict[str, List[Message]]) -> List[float]:
        # flatten the ids of all queues into an array
        return [message[KEY_FRAME_ID]
                    for queue_name in data
                    for message in data[queue_name]
                    if KEY_FRAME_ID in message]

    def get_skeletons(self, data: Dict[str, List[Message]]) -> Dict[str, People]:
        if self.single_person:
            list_of_skeletons = [i[KEY_SKELETON][0] for i in data if KEY_SKELETON in i and len(i[KEY_SKELETON]) > 0]
        else:
            #list_of_skeletons = [skeleton for i in data if KEY_SKELETON in i for skeleton in i[KEY_SKELETON]]
            list_of_skeletons = [skeleton 
                                for queue_name in data
                                for message in data[queue_name]
                                if KEY_SKELETON in message
                                for skeleton in message[KEY_SKELETON]
                                if self.processable(skeleton, queue_name)]
        try:
            queue_name = "befine/jetsonzed03"
            # print([skeleton 
            #                     for message in data[queue_name]
            #                     if KEY_SKELETON in message
            #                     for skeleton in message[KEY_SKELETON]
            #                     if self.processable(skeleton, queue_name)])
        except Exception as e:
            pass
        
        filtered_list_of_skeletons = [[coords if coords and None not in coords else [] for coords in skeleton]
                                      for skeleton in list_of_skeletons if skeleton]
        return filtered_list_of_skeletons
    
    def processable(self, skeleton: Person, queue_name: str):
        # skip checks if not indicated
        if queue_name not in VALID_BOXES:
            return True
        
        
        box_centered = VALID_BOXES[queue_name]
        box_limited = [[box_centered[i]-box_centered[i+3]/2, box_centered[i]+box_centered[i+3]/2] for i in range(3)]
        # now, get the person only if it is in the entire box. None and nan value does not concur to the check
        validity = [  box_limited[i][0] < joint[i] < box_limited[i][1]
         for joint in skeleton
         for i in range(min(3, len(joint))) 
         if not(joint[i] is None or math.isnan(joint[i]))]
        # if queue_name == "befine/jetsonzed03":
        #     print("SELECTING PROCESSABLE:")
        #     print(box_limited)
        #     print(skeleton)
        #     print(any(validity))
        
        # at least a VALID point inside the range. any([]) is False
        return any(validity)