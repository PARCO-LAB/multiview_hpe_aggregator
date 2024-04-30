#!/usr/bin/env python
"""
Core funciton for aggregation
"""

import json
import logging
import math
import os
import time

import numpy as np

# from communication import MqttCommunication, KafkaCommunication
from communication import BasicJsonCommunication

from fusion import SpatialFusion, TemporalFusion, SpatialFusionLog
from skeleton import Skeleton
from util import (KEY_FRAME_ID, KEY_MESSAGE, KEY_SKELETON, RESULTS_FOLDER,
                  VALID_BOXES, GracefulKiller, Log, time_ns, GlobalOption)
from util.constant import Joints

from util.ctyping import *

log = Log(__name__, enable_console=True, enable_file=False)

if not os.path.exists(RESULTS_FOLDER):
    os.mkdir(RESULTS_FOLDER)

class Aggregator:
    dumper: List[Any] = []
    current_iter: int = 0
    """Aggregator main class"""
    def __init__(self, subscriber : BasicJsonCommunication, step=None, window=None, single_person=False, publisher:typing.Optional[typing.Union[BasicJsonCommunication, BasicJsonCommunication]]=None, debug=True, log_lvl=logging.DEBUG):
        self.subscriber = subscriber
        self.publisher = publisher
        self.wakeup_time = step or 60.0
        self.step = step or 60.0
        self.window_to_select = (window or self.step) * 0.5
        self.debug = debug
        self.data = []
        self.fusion = TemporalFusion()
        self.aggregated_pdu = 0
        self.single_person = single_person

        self.curr_time = 0
        
        log.set_level(log_lvl)
        SpatialFusionLog.set_level(log_lvl)
        self.options = None

    def publish_configuration(self):
        """ publish the current config """
        pass
        # for (topic, box) in VALID_BOXES.items():
        #     if type(self.publisher) is MqttCommunication:
        #         self.publisher.publish_with_topic(topic + "/options/aggregator_box", box)

    def set_options(self, options, config_path=None):
        """ set options for the aggregator """
        # TODO: check options format
        self.options = options
        if config_path: 
            with open(config_path, "w") as fd:
                json.dump(self.options, fd)
        # TODO: manage options for core operations

    def _getData(self):
        subscriber_data = self.subscriber.get_skeletons_interval(self.curr_time, self.window_to_select)
        # subscriber_data is a dict with association topic:skeletons[]
        curr_time_data = subscriber_data
        
        # if no data retrieved, assume there is no data
        if len(curr_time_data) == 0:
            return None
        # self.aggregated_pdu += len(curr_time_data)
        # print('------')
        # print(curr_time_data)
        # print(len(curr_time_data))
        # if(len(curr_time_data) > 0):
        #     print()
        # self.aggregated_pdu += sum([len(curr_time_data[q]) for q in curr_time_data])
        
        timestamps = self.get_timestamps(curr_time_data)
        frame_ids = self.get_frame_ids(curr_time_data)
        skeletons = self.get_skeletons(curr_time_data)
        log.i(f"==== {len(timestamps)} frames ==== : Aggregation time step {self.curr_time} extracted: {timestamps}")

        if(len(timestamps) == 0):
            # no detections available, it means no information from cameras.
            #  Since the time advancement RELIES on cam data, let's just
            # preten we have a bad wakeup call, and do nothing 
            # return
            # return None
            return {}
        
        # well, we have data, maybe reset some flags that keep tracks of
        
        # timestamp is ALWAYS the last time checked!
        # self.step = self.subscriber.last_latency
        
        skeletons_np_squashed, skeletons_np_tosquash = Skeleton.divide_single_and_multi(skeletons)
        skeletons_np_squashed = np.array([s.person for s in skeletons_np_squashed])
        skeletons_np = skeletons_np_tosquash
        camera_positions = np.array(list(self.subscriber.camera_positions.values()))
        
        spatial_fusion = SpatialFusion.run(skeletons_np, camera_positions, mode=GlobalOption.SpatialFusion.MODE)
        if(len(skeletons_np_squashed) == 0):
            skeletons_np_squashed = np.empty(shape=[0, 18, 3])
        if(len(spatial_fusion) == 0):
            spatial_fusion = np.empty(shape=[0, 18, 3])
        else:
            spatial_fusion = np.array([s.person for s in spatial_fusion])
        spatial_fusion = np.append(spatial_fusion, skeletons_np_squashed, axis=0)
        
        if GlobalOption.TemporalFusion.ENABLE:
            temporal_fusion = self.fusion.run(spatial_fusion).get_history()
            fusion = temporal_fusion
        else:
            fusion = [{'keypoints': sk.tolist(), 'body_id':idx} for idx, sk in enumerate(spatial_fusion)]

        curr_data = {KEY_MESSAGE: max(timestamps), "con": fusion, "frame_ids": frame_ids}
        return curr_data
    
    ii = 0
    def _getDataCustom(self):
        self.ii = self.ii + 1
        
        subscriber_data = self.subscriber.get_skeletons_interval(self.curr_time, self.window_to_select)
        # subscriber_data is a dict with association topic:skeletons[]
        curr_time_data = subscriber_data

        # if(self.ii == 1):
        #     print(subscriber_data)


        # if no data retrieved, assume there is no data, to halt the program
        if len(curr_time_data) == 0:
            return None
        # self.aggregated_pdu += len(curr_time_data)
        # print('------')
        # print(curr_time_data)
        # print(len(curr_time_data))
        # if(len(curr_time_data) > 0):
        #     print()
        # self.aggregated_pdu += sum([len(curr_time_data[q]) for q in curr_time_data])

        
        timestamps = self.get_timestamps(curr_time_data)
        frame_ids = self.get_frame_ids(curr_time_data)
        skeletons = self.get_skeletons(curr_time_data)
        log.i(f"==== {len(timestamps)} frames ==== : Aggregation time step {self.curr_time} extracted: {timestamps}")
        
        if(len(timestamps) == 0):
            # no detections available, it means no information from cameras.
            #  Since the time advancement RELIES on cam data, let's just
            # preten we have a bad wakeup call, and do nothing 
            # return
            # return None
            return {}
        # if(self.ii == 100):
            # print(frame_ids)
            # print(curr_time_data)
            # print(len(skeletons))
            # print(skeletons[0][0].person)
            # print(skeletons[1][0].person)
            # print(skeletons[2][0].person)
            # print(skeletons[3][0].person)
            # print(skeletons[4][0].person)
            # exit(1)
        
        # well, we have data, maybe reset some flags that keep tracks of
        
        # timestamp is ALWAYS the last time checked!
        # self.step = self.subscriber.last_latency
        
        skeletons_np_squashed, skeletons_np_tosquash = Skeleton.divide_single_and_multi(skeletons)
        skeletons_np_squashed = np.array([s.person for s in skeletons_np_squashed])
        skeletons_np = skeletons_np_tosquash
        camera_positions = np.array(list(self.subscriber.camera_positions.values()))
        
        spatial_fusion = SpatialFusion.run(skeletons_np, camera_positions, mode=GlobalOption.SpatialFusion.MODE)
        if(len(skeletons_np_squashed) == 0):
            skeletons_np_squashed = np.empty(shape=[0, 18, 3])
        if(len(spatial_fusion) == 0):
            spatial_fusion = np.empty(shape=[0, 18, 3])
        else:
            spatial_fusion = np.array([s.person for s in spatial_fusion])
        spatial_fusion = np.append(spatial_fusion, skeletons_np_squashed, axis=0)
        
        if GlobalOption.TemporalFusion.ENABLE:
            temporal_fusion = self.fusion.run(spatial_fusion).get_history()
            fusion = temporal_fusion
        else:
            fusion = [{'keypoints': sk.tolist(), 'body_id':idx} for idx, sk in enumerate(spatial_fusion)]

        curr_data = {KEY_MESSAGE: max(timestamps), "con": fusion, "frame_ids": frame_ids}
        return curr_data

    def loopCustom(self, outfile: str):
        killer = GracefulKiller()
        while not killer.kill_now:
            log.d(f"Processing tick number {self.ii}")
            if not self.runOnceCustom():
                killer.exit_gracefully()
        # temporary dump
        with open(outfile, 'w') as f:
            json.dump(self.dumper, f)
    
    def runOnceCustom(self):
        # if self.ii == 136:
        #     breakpoint()
        curr_data = self._getDataCustom()


        # if(self.ii == 100):
        #     print(curr_data)
        #     exit(1)
        if curr_data is not None:
            CONTINUOUS_STATE_PARTS = [
                "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", 
                "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
                "right_knee", "left_ankle", "right_ankle", "neck"]
            
            data_con = curr_data["con"]
            # transform from "con" to "continousState"
            msg = {
                "timestamp": curr_data['timestamp'],
                "kp3d": [],
                "kp2d": [],
                "continuousState" : [],
                # "frame_id": self.current_iter
                "frame_id": curr_data["frame_ids"][0]
            }
            self.current_iter = self.current_iter+1
            for d in data_con:
                person_3d = {}
                person_2d = {}
                for i, joint in enumerate(CONTINUOUS_STATE_PARTS):
                    if(not math.isnan(d['keypoints'][i][0])):
                        person_3d[joint] = d['keypoints'][i]
                        person_2d[joint] = json.loads(json.dumps(d['keypoints'][i]))
                        person_2d[joint][2] = 0.9
                
                if(len(person_3d.keys()) > 0):
                    msg["kp3d"].append(person_3d)
                    msg["kp2d"].append(person_2d)
            msg['continuousState'] = [
                [ person[p][:3] if p in person else [] for p in CONTINUOUS_STATE_PARTS ]
                for person in msg["kp3d"]]
            # for kp3D in msg["continuousState"]:
            #     kp3D.append(list(np.array(kp3D["left_shoulder"]) - np.array(kp3D["right_shoulder"]) / 2)#type:ignore
            #                 if "left_shoulder" in kp3D and "right_shoulder" in kp3D else [])
            #     kp3D.append(list(np.array(kp3D["left_hip"]) - np.array(kp3D["right_hip"]) / 2) #type:ignore
            #                 if "left_hip" in kp3D and "right_hip" in kp3D else [])
            self.dumper.append(msg)
            # if self.ii == 350:
            # print(msg)

        return curr_data is not None
    
    def runOnce(self, skip=False):
        if skip:
            curr_data = None
        else:
            curr_data = self._getData()

        if curr_data is None:
            curr_data = {KEY_MESSAGE: self.curr_time, "con": [], "frame_ids": []}

        if self.publisher:
            log.d("Publish data in {}".format(self.publisher.publish_info()))
            self.publisher.publish(curr_data)
    
    def loop(self, simulate=True):
        self.publish_configuration()

        # wait until at least 1 valid message
        # while self.subscriber.last_msg_timestamp == -1:
        #     time.sleep(0.5)
        # self.curr_time = self.subscriber.last_msg_timestamp
        self.curr_time = 0

        killer = GracefulKiller()
        while not killer.kill_now:
            try:
                t = time_ns()

                has_new_messages = True #self.subscriber.event.wait(self.window_to_select / 1000)
                if not has_new_messages:
                    # it is unfortunate, we have no new event! Let's try again next time, go to 
                    # sleep now
                    self.runOnce(True)
                    continue
                self.curr_time = self.subscriber.last_max_msg_timestamp
                self.subscriber.event.clear()
                self.runOnce()

                time_elapsed = time_ns() - t
                fps = 1e9 / (time_elapsed)
                log.i("Aggregation time step {} - fps: {};".format(self.curr_time, fps))

                # wait the window time
                amount_to_sleep = self.wakeup_time/1000 - time_elapsed/1e9
                if(amount_to_sleep > 0):
                    time.sleep(amount_to_sleep)
            except Exception as e:
                # log the error, but continue to process
                log.e(e)

    def get_timestamps(self, data: Queues) -> List[float]:
        # flatten the timestamp of all queues into an array
        return [message[KEY_MESSAGE] 
                    for queue_name in data
                    for message in data[queue_name]
                    if KEY_MESSAGE in message]

    def get_frame_ids(self, data: Queues) -> List[float]:
        # flatten the ids of all queues into an array
        return [message[KEY_FRAME_ID]
                    for queue_name in data
                    for message in data[queue_name]
                    if KEY_FRAME_ID in message]

    def get_skeletons(self, data: Queues) -> List[Tuple[SkeletonSingle, int]]:
        '''Get list of skeletons. Differentiate if skeleton span multiple boxes'''
        #list_of_skeletons = [skeleton for i in data if KEY_SKELETON in i for skeleton in i[KEY_SKELETON]]
        # get the skeleton and in how many boxes it is seen
        # list_of_skeletons = [( skeleton, queue_name, sum([self.processable(skeleton, q[0], True) for q in data]))
        #                     for queue_name in data
        #                     for message in data[queue_name]
        #                     if KEY_SKELETON in message
        #                     for skeleton in message[KEY_SKELETON]
        #                     if self.processable(skeleton, queue_name[0])]

        list_of_skeletons = []
        for queue_name in data:
            skeleton_queue = []
            for message in data[queue_name]:
                if KEY_SKELETON in message:
                    for skeleton in message[KEY_SKELETON]:
                        # ensure it is processable from MY point of view
                        if self.processable(skeleton, queue_name[0]):
                            # tell me if it is processable ALSO from OTHER point of views
                            data_to_append = (skeleton, queue_name, sum([self.processable(skeleton, q[0], True) for q in data]))
                            skeleton_queue.append(data_to_append)
            # TODO hack retain only ONE skeleton per point of view
            def number_of_keyponts(person):
                p=person[0]
                n_kps = [1 if coords and None not in coords else 0 for coords in p]
                return n_kps
            skeleton_queue.sort(key=number_of_keyponts)
            # if(len(skeleton_queue) > 0):
            #     skeleton_queue = [skeleton_queue[0]]
            
            list_of_skeletons.extend(skeleton_queue)
            
        
        filtered_list_of_skeletons = [
            # while not the safest thing to do, we are using type ignore because it is an edge function, and it must interpret
            # what is coming from a generic queue message. From now on, everything will be strongly typed!
            (SkeletonSingle.from_list([coords if coords and None not in coords else [] for coords in skeleton],  # type: ignore
                                     [queue_name[1]],
                                     [queue_name[0]],
                                     ),n_boxes)
                                      for skeleton,queue_name,n_boxes in list_of_skeletons if skeleton]
        
        # return only valid skeletons
        valid_skeleton =  [f for f in filtered_list_of_skeletons if f[0].check_valid(GlobalOption.MINIMUM_POINTS_SKELETON)]
        # gather ONLY ONE skeleton per queue. The one with most keypoint
        
        return valid_skeleton
        
    def processable(self, skeleton: PersonArray, queue_name: str, to_log: bool = False):
        # get the valid joints. This is a bool array which check if each joint is valid
        validity = [  sum([1
         for i in range(min(3, len(joint))) 
         if not(joint[i] is None or math.isnan(joint[i]))]
         )==3 # sum()>=3 instead of all because we neat at least 1 valid point!
         for joint in skeleton
         ]
        
        CONTINUOUS_STATE_PARTS = [
                "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", 
                "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
                "right_knee", "left_ankle", "right_ankle", "neck"]
        invalid_parts = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
        # get indexes of invalid
        invalid_indexes = [ idx for idx, v in enumerate(CONTINUOUS_STATE_PARTS) if v in invalid_parts ]
        # disable invalid joints
        validity = [ v if idx not in invalid_indexes else False for idx, v in enumerate(validity)]
        
        # at least a VALID point inside the range. any([]) is False
        # at least 4 points valid
        return sum(validity) >= GlobalOption.MINIMUM_POINTS_INSIDE_BOX