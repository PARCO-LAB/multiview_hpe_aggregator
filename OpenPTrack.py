#!/usr/bin/env python
"""
Core funciton for aggregation
"""

import json
import logging
import math
import os
import time
from typing import Optional
from scipy.optimize import linear_sum_assignment
import numpy as np
import copy
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints
import scipy
# from communication import MqttCommunication, KafkaCommunication
from communication import BasicJsonCommunication

from filter._base_types import Detection
from filter.flk import FLKFilter
from filter.tracker import MaeveTracker, PersonTrackFactory

from fusion import SpatialFusion, TemporalFusion, SpatialFusionLog
from skeleton import Skeleton
from util import (KEY_FRAME_ID, KEY_MESSAGE, KEY_SKELETON, RESULTS_FOLDER,
                  VALID_BOXES, GracefulKiller, Log, time_ns, GlobalOption)
from util.constant import Joints

from util.ctyping import *


log = Log(__name__, enable_console=True, enable_file=False)

if not os.path.exists(RESULTS_FOLDER):
    os.mkdir(RESULTS_FOLDER)

def fx(x, dt):
    F = np.zeros((6,6))
    F[0:2,0:2] = np.array([[1, dt], [0, 1]])
    F[2:4,2:4] = np.array([[1, dt], [0, 1]])
    F[4:6,4:6] = np.array([[1, dt], [0, 1]])
    
    return np.dot(F, x)

def hx(x):
    return np.array([x[0], x[2], x[4]])

class TrackedSkeleton:
    def __init__(self, id : int, measure : np.array, dt=1/30,last_seen = 0):
        log.d("Creating skeleton "+str(id))
        self.id = id
        self.last_seen = last_seen
        self.kfs = []
        self.points = MerweScaledSigmaPoints(6, alpha=.1, beta=2., kappa=-1,sqrt_method=scipy.linalg.sqrtm)
        self.dt = dt
        for i in range(measure.shape[0]):
            if not np.any(np.isnan(measure[i,:])):
                kf = UnscentedKalmanFilter(dim_x=6, dim_z=3, dt=self.dt, fx=fx, hx=hx, points=self.points,sqrt_fn=scipy.linalg.sqrtm)
                kf.x = [measure[i,0],0.1,measure[i,1],0.1,measure[i,2],0.1]
                kf.P *= 0.2
                kf.P[1,1] = 100
                kf.P[3,3] = 100
                kf.P[5,5] = 100
                kf.R = np.eye(3)*0.05
                self.kfs.append(kf)
                kf.Q = 0.3
            else:
                self.kfs.append(None)
            
        # Centroid (K_im in the paper)
        kf = UnscentedKalmanFilter(dim_x=6, dim_z=3, dt=self.dt, fx=fx, hx=hx, points=self.points,sqrt_fn=scipy.linalg.sqrtm)
        centroid = np.nanmean(measure, axis=0)
        kf.x = [centroid[0],0,centroid[1],0,centroid[2],0]
        # kf.P *= 0.2
        kf.P = np.zeros((6,6))+0.2
        kf.P[1,1] = 100
        kf.P[3,3] = 100
        kf.P[5,5] = 100
        kf.R = np.eye(3)*0.05
        kf.Q = 0.3
        self.kfs.append(kf)
    
    def __eq__(self, other): 
        if not isinstance(other, TrackedSkeleton):
            # don't attempt to compare against unrelated types
            return False
        return self.id == other.id
    def update(self, measure):
        
        for i in range(measure.shape[0]):
            # If it's already initialized and the measure is valid
            if not np.any(np.isnan(measure[i,:])) and self.kfs[i] is not None:
                self.kfs[i].update(measure[i,:])
            # If it's not initialized but the measure is valid
            # P from https://github.com/OpenPTrack/open_ptrack_v2/blob/03a150df919c60f77babaa298b741711daae7d99/tracking/src/kalman_filter3d.cpp#L130
            elif not np.any(np.isnan(measure[i,:])) and self.kfs[i] is None:
                self.kfs[i] = UnscentedKalmanFilter(dim_x=6, dim_z=3, dt=self.dt, fx=fx, hx=hx, points=self.points,sqrt_fn=scipy.linalg.sqrtm)
                self.kfs[i].x = [measure[i,0],0,measure[i,1],0,measure[i,2],0]
                # self.kfs[i].P *= 0.2
                self.kfs[i].P = np.zeros((6,6))+0.2
                self.kfs[i].P[1,1] = 100
                self.kfs[i].P[3,3] = 100
                self.kfs[i].P[5,5] = 100
                self.kfs[i].R = np.eye(3)*0.05 
                self.kfs[i].Q = 0.3
        self.kfs[-1].update(np.nanmean(measure, axis=0))
    
    def predict_centroid(self,pos):
        kf2 = copy.deepcopy(self.kfs[-1])
        kf2.update(pos)
        return hx(kf2.x)

    def predict_state(self):
        kf2 = copy.deepcopy(self.kfs[-1])
        kf2.predict()
        return hx(kf2.x)
    
    def predict(self):
        for kf in self.kfs:
            if kf is not None:
                kf.P = np.abs(kf.P)
                kf.predict()
    
    def covariance(self):
        return np.diag([self.kfs[-1].P[0,0],self.kfs[-1].P[2,2],self.kfs[-1].P[4,4]])
    
    def to_numpy(self):
        pos = []
        for kf in self.kfs:
            if kf is not None:
                pos.append(hx(kf.x).tolist())
            else:
                pos.append([np.nan,np.nan,np.nan])
        pos.pop() # Remove centroid
        return np.array(pos)

class OpenPTrack:
    dumper: List[Any] = []
    current_iter: int = 0
    tracker: Optional[MaeveTracker]

    """Aggregator main class"""
    def __init__(self, subscriber : BasicJsonCommunication, step=None, window=None, single_person=False, publisher:typing.Optional[typing.Union[BasicJsonCommunication, BasicJsonCommunication]]=None, debug=True, log_lvl=logging.DEBUG, enable_tracker=False):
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

        self.tracker = MaeveTracker(ptf = PersonTrackFactory(FLKFilter(18))) if enable_tracker else None

        # Specific for OpenPTrack
        self.timeout_OpenPTrack = 8
        self.epsilon_distance = 0.5
        self.name = 0
        self.tracked_skeletons = []

    def data_association(self,WSi, T, epsilon):
        """
        Perform data association to match detections with existing tracks.

        Parameters:
            WSi (list): A new detection set from sensor i in the world reference frame.
            T (list of KFs): The current set of tracked persons' poses.
            epsilon (float): Maximum distance for a detection to be considered for association.

        Returns:
            M (list): Associations between detections and tracks as tuples (detection, track).
            N (list): Detections without an association (to initialize new tracks).
            To (list): Tracks without an associated detection (to consider for removal).
        """
        log.d("Associating "+str(len(WSi))+" to "+str(len(T))+" skeletons")
        To = []  # Tracks without associated detections
        M = []
        associated_detections = []
        associated_tracks = []
        if len(T) > 0:
            C = np.zeros((len(WSi), len(T)))  # Cost matrix
            # Compute cost matrix
            for j, Ti in enumerate(T):
                for i, Sj in enumerate(WSi):
                    xt = np.nanmean(Sj, axis=0)  # Centroid of detection Sj
                    zt = Ti.predict_centroid(xt)      # Prediction of the centroids if Sj were associated
                    z_hat = Ti.predict_state()  # Predicted state
                    z_diff = zt - z_hat        # Innovation
                    S_cov = Ti.covariance()   # Covariance matrix of Kalman filter
                    # print(S_cov)
                    C[i, j] = z_diff.T @ np.linalg.inv(S_cov) @ z_diff
            
            C = np.nan_to_num(C,nan = np.nanmax(C) )  
            # Solve association problem using Hungarian algorithm
            row_ind, col_ind = linear_sum_assignment(C)

            for i, j in zip(row_ind, col_ind):
                if C[i, j] < epsilon:
                    M.append((WSi[i], T[j]))  # Match valid associations
                    associated_detections.append(WSi[i])
                    associated_tracks.append(T[j])
            
        # Find unassociated detections and tracks
        N = []
        for a in WSi:
            present = False
            for b in associated_detections:
                if np.all((a == b) | (np.isnan(a) & np.isnan(b))):
                    present = True
                    break
            if not present:
                N.append(a)
                    
        # [Sj for Sj in WSi if Sj not in associated_detections]
        To = [Ti for Ti in T if Ti not in associated_tracks]

        # print("WSi:",WSi)
        # print("M:",M,"\n")
        # print("N:",N,"\n")
        # print("To:",To,"\n")

        return M, N, To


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

    ii = 0
    def _getData(self) -> AggregatorData:
        self.ii = self.ii + 1

        # subscriber_data = self.subscriber.get_skeletons_interval(self.curr_time, self.window_to_select)
        subscriber_data = self.subscriber.get_skeletons_interval_timestamp(self.curr_time, self.window_to_select)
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
        
        # Divide skeleton by cameras
        skeletons = [s[0] for s in skeletons]
        sk_cameras = {}
        for s in skeletons:
            if s.queues_s[0] not in sk_cameras.keys():
                sk_cameras[s.queues_s[0]] = []        
            sk_cameras[s.queues_s[0]].append(s.person)
        
        for cam in sk_cameras.keys():
            sk = sk_cameras[cam]
            log.d(f"Aggregating {len(sk)} measurements from camera {cam} on {len(self.tracked_skeletons)} models")
            # Associate skeletons (from the Carraro2018 paper algorithm)
            ass_skeletons, new_skeletons, lost_skeletons = self.data_association(sk,self.tracked_skeletons,self.epsilon_distance)
        
            log.d(f"{len(ass_skeletons)} aggregated, {len(new_skeletons)} new, {len(lost_skeletons)} lost")
            
            # Update the associated skeletons
            self.tracked_skeletons = []
            for tup in ass_skeletons:
                measures = tup[0]
                ass_skel = tup[1]
                ass_skel.update(np.array(measures))
                ass_skel.last_seen = max(timestamps)
                self.tracked_skeletons.append(ass_skel)
            
            # Add new skeletons
            for new_skel in new_skeletons:
                self.tracked_skeletons.append(TrackedSkeleton(self.name, new_skel,dt=1/30, last_seen=max(timestamps)))
                self.name += 1
            
            for lost_skel in lost_skeletons:
                if max(timestamps)-lost_skel.last_seen > 1000*self.timeout_OpenPTrack:
                    log.d("Timeout for skeleton "+str(lost_skel.id)+" ("+ str(round(max(timestamps)-lost_skel.last_seen,2)) + " ms)")
                else:
                    lost_skel.predict()
                    self.tracked_skeletons.append(lost_skel)
        
        # if self.ii == 49:
        #     exit()
        
        # Fake output for debug only
        curr_data = {KEY_MESSAGE: max(timestamps), "con": [{'keypoints': s.to_numpy().tolist(), 'body_id': s.id} for s in self.tracked_skeletons], "frame_ids": frame_ids}
        return curr_data
    
    def loopCustom(self, outfile: str):
        killer = GracefulKiller()
        while not killer.kill_now:
            log.d(f"Processing tick number {self.ii}")
            if not self.runOnce(dump=True):
                killer.exit_gracefully()
        # temporary dump
        with open(outfile, 'w') as f:
            json.dump(self.dumper, f)
    
    def runOnce(self, skip=False, dump=False):
        gathered_data = True
        if skip:
            curr_data = None
        else:
            curr_data = self._getData()

        if curr_data is None or curr_data == {}:
            gathered_data = False
            curr_data = {KEY_MESSAGE: self.curr_time, "con": [], "frame_ids": []}

        if self.tracker is not None:
            detections = curr_data["con"]
            # for data in curr_data["con"]
            tracks = self.tracker.update_tracks(detections)
            # add the detection only if it is valid
            detections_to_sub = []
            for t in tracks:
                person_filtered = t.filter_detection()
                if(sum([len(d) for d in person_filtered["keypoints"]]) > 0):
                    detections_to_sub.append(person_filtered)
            curr_data["con"] = detections_to_sub

        if self.publisher:
            log.d("Publish data in {}".format(self.publisher.publish_info()))
            self.publisher.publish(curr_data)
        
        # dump to file if requested
        if dump and  curr_data is not None:
            CONTINUOUS_STATE_PARTS = [
                "nose", "left_ear", "right_ear", "left_shoulder", "right_shoulder", 
                "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
                "right_knee", "left_ankle", "right_ankle", "neck"]
            # CONTINUOUS_STATE_PARTS = [
            #     "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", 
            #     "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
            #     "right_knee", "left_ankle", "right_ankle", "neck"]
            
            data_con = curr_data["con"]
            # transform from "con" to "continousState"
            msg = {
                "timestamp": curr_data['timestamp'],
                "kp3d": [],
                "kp2d": [],
                "continuousState" : [],
                "frame_id": self.current_iter,
                # "frame_id": curr_data["frame_ids"][0]
                "track_ids": [ d['body_id'] for d in data_con]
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
        return gathered_data
    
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