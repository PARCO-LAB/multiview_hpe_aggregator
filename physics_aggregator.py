import math
import json
import logging
from logging import DEBUG
from communication.simple_json_communication import BasicJsonCommunication
from core import Aggregator
try:
    from COMETH import DynamicSkeleton, Skeleton
except ImportError:
    # COMETH main moved its Python package one level below the repository root
    # and removed the root-level re-exports used by older revisions.
    from COMETH.COMETH import DynamicSkeleton, Skeleton
from util import Log, KEY_MESSAGE, GlobalOption
from skeleton import Skeleton as Skeleton_agg
import numpy as np
from typing import List
from scipy.optimize import linear_sum_assignment
from fusion import SpatialFusion, TemporalFusion, SpatialFusionLog
import concurrent.futures
import time
import os

log = Log(__name__, enable_console=True, enable_file=False)

class DynamicAggregator(Aggregator):
    
    def __init__(self, subscriber: BasicJsonCommunication, step=None, window=None, single_person=False, publisher: BasicJsonCommunication | None = None, debug=True, log_lvl=logging.DEBUG, enable_tracker=False):
        super().__init__(subscriber, step, window, single_person, publisher, debug, log_lvl, enable_tracker)
        self.dynamic_skeletons : List[DynamicSkeleton] = []
        cometh_dir = os.path.join(os.path.dirname(__file__), "COMETH")
        cometh_package = os.path.join(cometh_dir, "COMETH")
        self.s12 = Skeleton(os.path.join(cometh_package, "BODY12.xml"))
        # Both supported revisions keep BODY15_constrained_3D in the Python
        # package. Passing its path works with both APIs and preserves the
        # aggregator's BODY12-to-BODY15 mapping; COCO_constrained_3D has a
        # different keypoint order and is not a drop-in replacement here.
        self.cometh_config = os.path.join(cometh_package, "BODY15_constrained_3D.xml")
        # mapping intended (need to be verified THOUROUGHLY) as found in dynamic skeleton
        # ['RKnee', 'LWrist', 'RHip', 'RShoulder',  'LElbow', 'LHip', 'RElbow', 'RWrist', 'LKnee', 'LShoulder', 'RAnkle', 'LAnkle']
        self.mapping = [14, 9, 12, 6,  7, 11, 8, 10, 13, 5, 16, 15]
        # the REAL mapping is -2 index behind because conventions missing l/r eyes
        self.mapping = [i - 2 for i in self.mapping]
        
        self.qpIK_problems = {}     # problem storage
        self.name = -1
        log.set_level(log_lvl)
        
        self.lsa_treshold = GlobalOption.LSA_TRESHOLD
        self.max_velocity = GlobalOption.MAXIMUM_VELOCITY # Unused!
        self.timeout = GlobalOption.COMETH_TIMEOUT
        self.smoothing = GlobalOption.SMOOTHING_FACTOR
        self.delta_time = GlobalOption.COMETH_DELTA_TIME

    def _new_dynamic_skeleton(self, name):
        skeleton = DynamicSkeleton(
            config=self.cometh_config,
            name=name,
            max_velocity=self.max_velocity,
        )
        # COMETH main leaves its keypoint positions uninitialized in __init__;
        # remove_outlier_measurements() initializes them when the root is NaN.
        # Use that existing initialization path instead of letting it index None.
        if skeleton.keypoints_dict["Root"].pos is None:
            pos = skeleton.correct(np.array(
                skeleton._nimble.getJointWorldPositions(skeleton.joints)
            )).reshape(-1, 3)
            skeleton.s12_base.load_from_numpy(pos, skeleton.kps)
            # COMETH main also removed the initial model-to-BODY12 copy. Restore
            # it because estimate_scale() uses this skeleton before the first IK.
            skeleton.skeleton_from_nimble.load_from_BODY12(skeleton.s12_base)
            skeleton.keypoints_dict["Root"].pos = np.full(3, np.nan)
        return skeleton


    # Function that fits the model to the measurements
    def fit_model(self, s : DynamicSkeleton,dt=100):
        log.d("Fit model " + str(s.name) + " with " + str(len(s.measurements)) + " measurements. (dt="+str(dt)+"ms)")
        # Follow the average of the measurements
        average_matrix = np.nanmean(np.array(s.measurements), axis=0)
        target = average_matrix[self.mapping,:]
        self.s12.load_from_numpy(target,s.kps)
        s.load_from_BODY12(self.s12)
        
        s.estimate_scale()
        log.d(f"Height: {np.mean(s.height_history)} {np.mean(s.skeleton_from_nimble.height_history)}")
        
        # V1: remove keypoints that form a bone too long for the scale.
        # to come back to v0, just comment the following line
        s.remove_outlier_measurements(self.mapping)
        
        # move the skeleton towards the target (if there are still targets)
        if s.measurements:
            s.filter([m[self.mapping,:] for m in s.measurements],to_predict=True,Q=self.smoothing,dt=dt)
        

    def _getData(self):
        # self.ii = self.ii + 1
        
        subscriber_data = self.subscriber.get_skeletons_interval_timestamp(self.curr_time, self.window_to_select)
        # subscriber_data is a dict with association topic:skeletons[]
        curr_time_data = subscriber_data

        # if no data retrieved, assume there is no data, to halt the program
        if len(curr_time_data) == 0:
            return None

        timestamps = self.get_timestamps(curr_time_data)
        frame_ids = self.get_frame_ids(curr_time_data)
        skeletons = self.get_skeletons(curr_time_data)
        log.i(f"==== {len(timestamps)} frames ==== : Aggregation time step {self.curr_time} extracted: {timestamps}")
        
        # if len(timestamps) == 0:
        if len(timestamps) == 0 or any([t == -1 for t in timestamps]):
            # no detections available, it means no information from cameras.
            #  Since the time advancement RELIES on cam data, let's just
            # preten we have a bad wakeup call, and do nothing 
            log.d("No measurements found")
            return {}

        # ----------------- Measurements cleaning -----------------
        # # At this point, there is at least one skeleton
        
        skeletons = [s[0] for s in skeletons]
        skeletons = SpatialFusion.remove_infinity(skeletons)
        valid_kps_count = Skeleton_agg.count_valid(skeletons)

        # Filter skeletons for kps amount. At the moment done in skeleton retrieval too
        skeletons = [s for i, s in enumerate(skeletons) if valid_kps_count[i] >= GlobalOption.MINIMUM_POINTS_SKELETON]
            
        # # Remove the skeletons with ankle under/over a certain height
        # for skel in skeletons:
        #     mapped_skel = np.array(skel.person)[self.mapping,:]
        #     if GlobalOption.ARROW_UP * mapped_skel[GlobalOption.LANKLE_IDX, GlobalOption.HEIGHT_AXIS] > GlobalOption.MAXIMUM_HEIGHT_ANKLE or \
        #        GlobalOption.ARROW_UP * mapped_skel[GlobalOption.LANKLE_IDX, GlobalOption.HEIGHT_AXIS] < GlobalOption.MINIMUN_HEIGHT_ANKLE or \
        #        GlobalOption.ARROW_UP * mapped_skel[GlobalOption.RANKLE_IDX, GlobalOption.HEIGHT_AXIS] > GlobalOption.MAXIMUM_HEIGHT_ANKLE or \
        #        GlobalOption.ARROW_UP * mapped_skel[GlobalOption.RANKLE_IDX, GlobalOption.HEIGHT_AXIS] < GlobalOption.MINIMUN_HEIGHT_ANKLE:
        #         skeletons.remove(skel)
        
        
        # Additional cleaning - V2
        for _i,skel in enumerate(skeletons):
            # Remove the keypoints that are below the floor
            for j,kp in enumerate(skel.person):
                if GlobalOption.ARROW_UP*kp[GlobalOption.HEIGHT_AXIS] < 0:
                    skeletons[_i].person[j] = [np.nan, np.nan, np.nan]
            # Remove the skeleton if all mapped keypoints are nan
            if np.all(np.isnan(np.array(skel.person)[self.mapping,:])):
                skeletons.remove(skel)  
        

        # ----------------- Measurements preparation -----------------
        # At this point I'm "pretty sure" that measurements are noisy but 
        # valid -> all allucinations are removed.
        # Building a dictionary where each camera has N valid skeletons
        sk_cameras = {}
        for s in skeletons:
            if s.queues_s[0] not in sk_cameras.keys():
                sk_cameras[s.queues_s[0]] = []        
            sk_cameras[s.queues_s[0]].append(s)
        
        
        # Delete old measurements
        for s in self.dynamic_skeletons:
            s.measurements = []
            log.i(f'Timeout for model {s.name} ? {max(timestamps)-s.timestamp} > { min(len(s.height_history)*self.delta_time,self.timeout)}')
            if max(timestamps)-s.timestamp > min(len(s.height_history)*self.delta_time,self.timeout):
                # print("TIMEOUT:",len(s.height_history)*100,max(timestamps)-s.timestamp )
                self.dynamic_skeletons.remove(s)
                
        
        
        # ----------------- Skeleton-measurements assignment -----------------
        # Hungarian for each camera
        start = time.time()
        for cam in sk_cameras.keys():    
            sk = sk_cameras[cam]
            log.d(f"Aggregating {len(sk)} measurements from camera {cam} on {len(self.dynamic_skeletons)} models")
            # define weight matrix
            size = max(len(sk),len(self.dynamic_skeletons))
            W = np.full((size,size),np.nan)
            # double for cicle for filling weights
            for i in range(len(sk)):
                for j in range(len(self.dynamic_skeletons)):
                    # Each row is the past skeleton, each column is the new measurement
                    W[j,i] = self.calculate_hungarian_weight(sk[i],self.dynamic_skeletons[j])
            
            # Place maximum weight to all fake matrices
            W = np.nan_to_num(W,nan = self.lsa_treshold+1 ) # if np.all(np.isnan(W)) else np.nanmax(W) 
            row_ind, col_ind = linear_sum_assignment(W) 
            
            # Assign the measurements to the models that minimize the cost
            for i,j in zip(row_ind,col_ind):
                
                # If it's not a good match
                if W[i,j] > self.lsa_treshold:
                    # if j is fake measurement, while i is right -> no measure detected for skeleton i                    
                    if j >= len(sk):
                        log.d("No valid measurement detected for model " + str(i))
                
                    # if i is fake model, while j is existing measurement -> create a new model and assign it
                    elif i >= len(self.dynamic_skeletons):
                        log.d("No valid model for measurement " + str(j))
                        new_skeleton = self._new_dynamic_skeleton(self.name+1)
                        self.name +=1
                        new_skeleton.measurements.append(sk[j].person)
                        new_skeleton.qpIK_problems = self.qpIK_problems
                        self.dynamic_skeletons.append(new_skeleton)
                        sk[j].queues[0] = self.dynamic_skeletons[i].name

                    # if the chosen model is real and the measure is not fake, but the score is too high -> create a new model to fit that
                    else:
                        log.d("Model " + str(self.dynamic_skeletons[i].name) + " cannot be paired with measurement " + str(j) + " (w=" + str(round(W[i,j],1)) + ")")
                        new_skeleton = self._new_dynamic_skeleton(self.name+1)
                        self.name +=1
                        new_skeleton.measurements.append(sk[j].person)
                        new_skeleton.qpIK_problems = self.qpIK_problems
                        self.dynamic_skeletons.append(new_skeleton)
                        sk[j].queues[0] = self.dynamic_skeletons[i].name
                
                # It's a valid assignment, so assign measure j to model i
                else:
                    log.d("Model " + str(self.dynamic_skeletons[i].name) + " must be paired with measurement " + str(j) + " (w=" + str(round(W[i,j],1)) + ")")
                    self.dynamic_skeletons[i].measurements.append(sk[j].person)
                    self.dynamic_skeletons[i].qpIK_problems = self.qpIK_problems
                    sk[j].queues[0] = self.dynamic_skeletons[i].name
        stop = time.time()
        log.d("Time elapsed for hungarian:"+str(stop-start))
        
        
        # ----------------- Skeleton fitting -----------------
        for s in self.dynamic_skeletons:
            
            # Set the skeleton timestamp if there has been a measurement collected
            if len(s.measurements) > 0:
                s.last_timestamp = s.timestamp
                s.timestamp = max(timestamps)
            
            # Clean from false keypoints if there are more than one measurement and is already initialized
            if len(s.measurements) > 1 and np.any(s._nimble.getPositions() != s.neutral_position):
                pos = s.to_numpy().reshape(-1,3)
                mat = np.array([m[self.mapping] for m in s.measurements])
                for kp in range(mat.shape[1]):
                    # If there are more than one target
                    if sum(~np.isnan(mat[:,kp,0])) > 1:
                        # Remove the fartherst keypoint
                        to_delete = np.nanargmax([DynamicAggregator.compute_distance(mat[m,kp,:],pos[kp,:]) for m in range(mat.shape[0])])
                        mat[to_delete,kp,:] = np.nan
                for dim,m in enumerate(s.measurements):
                    m[self.mapping] = mat[dim,:,:]
                    if np.all(np.isnan(m[self.mapping])):
                        s.measurements.pop(dim)

        # Move sequentially the model towards the measurements assigned
        for sk in self.dynamic_skeletons:
            # Do something if there are measurements
            if sk.measurements:
                dt = float((s.timestamp-s.last_timestamp)/1000) if sk.last_timestamp != 0 else self.delta_time
                self.fit_model(sk,dt=dt)
        
        # Parallel version (#TODO there may be a race contition on the dict)
        # with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        #     executor.map(self.fit_model, [s for s in self.dynamic_skeletons if s.measurements])
        
        # ----------------- Skeleton ankle-based cleaning -----------------
        # for sk in self.dynamic_skeletons:
        #     d = sk.to_numpy().reshape(-1,3)
        #     if GlobalOption.ARROW_UP * d[-2, GlobalOption.HEIGHT_AXIS] > GlobalOption.MAXIMUM_HEIGHT_ANKLE or \
        #        GlobalOption.ARROW_UP * d[-2, GlobalOption.HEIGHT_AXIS] < GlobalOption.MINIMUN_HEIGHT_ANKLE or \
        #        GlobalOption.ARROW_UP * d[-1, GlobalOption.HEIGHT_AXIS] > GlobalOption.MAXIMUM_HEIGHT_ANKLE or \
        #        GlobalOption.ARROW_UP * d[-1, GlobalOption.HEIGHT_AXIS] < GlobalOption.MINIMUN_HEIGHT_ANKLE:
        #         self.dynamic_skeletons.remove(sk)
        
        # ----------------- Skeleton output formatting -----------------
        fusion = []
        
        # This command is only for outputting the input before aggregation
        # Add this if u want to include also the input measurements in the visualization 
        # or Output only the correct result
        # - Uncomment this if you want the unrefined input from cameras
        # fusion = [{'keypoints': sk.person.tolist(), 'body_id':sk.queues[0]+10017} for idx, sk in enumerate(skeletons)]
        # - Uncomment this if you want the refined input with some keypoints removed
        # for sk in self.dynamic_skeletons:
        #     fusion += [{'keypoints': m.tolist(), 'body_id':sk.name+195} for m in sk.measurements]
        
        
        # Uncomment this if you want to have different colors in visualization for
        # each input skeleton, otherwise the same color is used for all associations
        # for new_id,el in enumerate(fusion):
        #     el["body_id"] = new_id+10017
                
        for sk in self.dynamic_skeletons:
            con = np.full((18,3),np.nan)
            to_mix = sk.to_numpy().reshape(-1,3)
            con[self.mapping,:] = to_mix
            # con[self.mask_ice,:] = to_mix[self.mapping_kps,:]
            fusion.append({'keypoints': con.tolist(), 'body_id':sk.name})
            
        curr_data = {KEY_MESSAGE: max(timestamps), "con": fusion, "frame_ids": frame_ids}
        
        return curr_data

    def calculate_hungarian_weight(self, s_measured : Skeleton_agg, s_model : DynamicSkeleton) -> float:
        # If the model skeleton is not yet initialized, we have to look at the previous positions
        # NB: s_model.measurements are the previously added measurements from other cameras.
        # It's for the case when the skeleton in new but it's seen by more than one camera
        if np.all(s_model._nimble.getPositions() == s_model.neutral_position) and s_model.measurements: # DEBUG V3: added " and s_model.measurements"
            scores = []
            for m in s_model.measurements:
                scores.append(self.compute_distance(np.nanmean(m,axis=0),np.nanmean(s_measured.person,axis=0)))
            return min(scores)
        elif np.any(s_model._nimble.getPositions() != s_model.neutral_position):
            pos3d = s_model.to_numpy().reshape(-1,3)
            res,distances  = self.compute_per_keypoint_distance(pos3d,s_measured.person[self.mapping,:])
            return np.partition(distances, 1)[1]
        return np.nan
    
    @staticmethod
    def compute_distance(A,B):
        return np.sqrt( (A[0]-B[0])**2 + (A[1]-B[1])**2 + (A[2]-B[2])**2 )
    
    @staticmethod
    def compute_per_keypoint_distance(A,B):
        distances = np.zeros(A.shape[0])
        for i in range(A.shape[0]):
            distances[i] = np.linalg.norm(A[i,:]-B[i,:])
        return np.nanmean(distances), distances
