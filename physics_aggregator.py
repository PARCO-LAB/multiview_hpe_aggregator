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
import inspect

log = Log(__name__, enable_console=True, enable_file=False)

class DynamicAggregator(Aggregator):

    RHIP, LHIP, RANKLE, LANKLE = 2, 5, 10, 11 # indices in self.mapping, and so in the pose of the models
    confirm_cameras = 2 # cameras that must see a new model to publish it at once
    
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
        
        self.qpIK_problems = {}     # cvxpy problems shared by the models (COMETH revisions before the compiled solver)
        self.name = -1
        log.set_level(log_lvl)
        
        self.lsa_treshold = GlobalOption.LSA_TRESHOLD
        self.max_velocity = GlobalOption.MAXIMUM_VELOCITY # replaces COMETH's QDOT_*_BOUND unless None
        self.timeout = GlobalOption.COMETH_TIMEOUT
        self.delta_time = GlobalOption.COMETH_DELTA_TIME
        self.last_step = None       # timestamp of the previous step (ms)

        # Floor for the IK, if this COMETH revision supports it
        self.floor = {}
        if np.isfinite(GlobalOption.COMETH_FLOOR_MARGIN) and "floor" in inspect.signature(DynamicSkeleton.qpIK).parameters:
            self.floor["floor"] = (GlobalOption.ARROW_UP * np.eye(3)[GlobalOption.HEIGHT_AXIS], -GlobalOption.COMETH_FLOOR_MARGIN)

        # Load the biomechanical model and compile the solver now, not when the first person appears
        model = self._new_dynamic_skeleton(None)

        # With a prior on the poses: IK that also weighs the cameras, the previous pose and the prior by their uncertainty
        self.prior, self.map_options = None, {}
        if GlobalOption.COMETH_PRIOR:
            from COMETH.COMETH.pose_prior import PosePrior
            dofs = [model._nimble.getDofByIndex(i).getName() for i in range(model._nimble.getNumDofs())]
            self.prior = PosePrior(GlobalOption.COMETH_PRIOR, dofs)
            if GlobalOption.COMETH_LIMITS:
                from COMETH.COMETH.joint_limits import JointLimits
                self.map_options["limits"] = JointLimits(GlobalOption.COMETH_LIMITS, dofs)
            if GlobalOption.COMETH_NETWORK:
                from COMETH.COMETH.hidden_keypoints import KeypointNetwork
                self.map_options["network"] = KeypointNetwork(GlobalOption.COMETH_NETWORK, model.kps)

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
        skeleton.qpIK_problems = self.qpIK_problems
        skeleton.cameras = set()    # cameras that measured the model in the current step
        skeleton.measurement_cameras = [] # and the camera of each measurement
        skeleton.hits = 0           # steps with at least one measurement
        skeleton.plausible_hits = 0 # of which the last ones in a row with a plausible pose
        skeleton.confirmed = False  # only confirmed models are published
        skeleton.pose = None        # its joints (joints x 3) after the last fit, None before the first one
        skeleton.spread = np.zeros((3,3)) # how far the wrong depths of its cameras may have moved it, see depth_spread()
        return skeleton

    def _add_model(self, measurement, camera):
        self.name += 1
        model = self._new_dynamic_skeleton(self.name)
        model.measurements.append(measurement)
        model.cameras.add(camera)
        model.measurement_cameras.append(camera)
        self.dynamic_skeletons.append(model)
        return model


    # Function that fits the model to the measurements
    def fit_model(self, s : DynamicSkeleton,dt=100): # dt in seconds
        camera_of = {id(m): c for m, c in zip(s.measurements, s.measurement_cameras)}
        log.d("Fit model " + str(s.name) + " with " + str(len(s.measurements)) + " measurements. (dt="+str(dt)+"s)")
        # Follow the average of the measurements
        average_matrix = np.nanmean(np.array(s.measurements), axis=0)
        target = average_matrix[self.mapping,:]
        self.s12.load_from_numpy(target,s.kps)
        s.load_from_BODY12(self.s12)
        
        s.estimate_scale()
        
        # V1: remove keypoints that form a bone too long for the scale.
        # to come back to v0, just comment the following line
        s.remove_outlier_measurements(self.mapping)
        
        # move the skeleton towards the target (if there are still targets)
        if s.measurements:
            targets = [m[self.mapping,:] for m in s.measurements]
            if self.prior is None:
                s.qpIK(targets,dt=dt,**self.floor)
            else:
                positions = [self.subscriber.camera_positions.get(camera_of[id(m)]) for m in s.measurements]
                s.mapIK(targets,positions,self.prior,dt=dt,up=GlobalOption.ARROW_UP * np.eye(3)[GlobalOption.HEIGHT_AXIS],**self.floor,**self.map_options)
            s.pose = s.to_numpy().reshape(-1,3)
        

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
        # Remove the skeletons whose mapped keypoints are all nan
        skeletons = [skel for skel in skeletons if not np.all(np.isnan(np.array(skel.person)[self.mapping,:]))]
        

        # ----------------- Measurements preparation -----------------
        # At this point I'm "pretty sure" that measurements are noisy but 
        # valid -> all allucinations are removed.
        # Building a dictionary where each camera has N valid skeletons
        sk_cameras = {}
        for s in skeletons:
            if s.queues_s[0] not in sk_cameras.keys():
                sk_cameras[s.queues_s[0]] = []        
            sk_cameras[s.queues_s[0]].append(s)
        
        
        # Delete old measurements and the models not seen for too long
        now = max(timestamps)
        for s in self.dynamic_skeletons:
            s.measurements = []
            s.cameras = set()
            s.measurement_cameras = []
        self.remove_lost(now)

        # ----------------- Skeleton-measurements assignment -----------------
        # Hungarian for each camera
        start = time.time()
        for cam, sk in sk_cameras.items():
            models = list(self.dynamic_skeletons)
            log.d(f"Aggregating {len(sk)} measurements from camera {cam} on {len(models)} models")
            # Each row is a model, each column a new measurement
            W = np.full((len(models), len(sk)), np.nan)
            for i, measured in enumerate(sk):
                joints = np.array(measured.person, dtype=float)[self.mapping,:]
                spread = self.depth_spread(cam, joints)
                for j, model in enumerate(models):
                    W[j,i] = self.calculate_hungarian_weight(joints, spread, model)
            # All the pairs over the threshold cost the same: none of them is accepted
            W = np.where(W <= self.lsa_treshold, W, self.lsa_treshold + 1)
            paired = {i: models[j] for j, i in zip(*linear_sum_assignment(W)) if W[j,i] <= self.lsa_treshold}

            for i, measured in enumerate(sk):
                model = paired.get(i)
                if model is None:
                    model = self._add_model(measured.person, cam)
                    log.d(f"New model {model.name} for measurement {i} of camera {cam}")
                else:
                    model.measurements.append(measured.person)
                    model.cameras.add(cam)
                    model.measurement_cameras.append(cam)
                measured.queues[0] = model.name
        stop = time.time()
        log.d("Time elapsed for hungarian:"+str(stop-start))
        
        
        # ----------------- Skeleton fitting -----------------
        for s in self.dynamic_skeletons:
            
            # Clean from false keypoints if there are more than one measurement and is already initialized
            if len(s.measurements) > 1 and s.pose is not None:
                mat = np.array([m[self.mapping] for m in s.measurements])
                self.remove_disagreeing(mat, s.pose)
                for m, cleaned in zip(s.measurements, mat):
                    m[self.mapping] = cleaned
                valid = [not np.all(np.isnan(m[self.mapping])) for m in s.measurements]
                s.measurements = [m for m, v in zip(s.measurements, valid) if v]
                s.measurement_cameras = [c for c, v in zip(s.measurement_cameras, valid) if v]

            # Set the skeleton timestamp if there has been a measurement collected
            if s.measurements:
                s.last_timestamp = s.timestamp
                s.timestamp = now
                s.hits += 1

        # Move sequentially the model towards the measurements assigned
        for sk in self.dynamic_skeletons:
            # Do something if there are measurements
            if sk.measurements:
                dt = float((sk.timestamp-sk.last_timestamp)/1000) if sk.last_timestamp != 0 else self.delta_time
                self.fit_model(sk,dt=dt)
                self.confirm(sk)
                self.update_spread(sk)

        self.merge_duplicates()
        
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
            if not sk.confirmed or sk.pose is None:
                continue
            con = np.full((18,3),np.nan)
            con[self.mapping,:] = sk.pose
            # con[self.mask_ice,:] = to_mix[self.mapping_kps,:]
            fusion.append({'keypoints': con.tolist(), 'body_id':sk.name})
            
        curr_data = {KEY_MESSAGE: max(timestamps), "con": fusion, "frame_ids": frame_ids}
        
        return curr_data

    def calculate_hungarian_weight(self, measured, spread, s_model : DynamicSkeleton) -> float:
        """
        Median distance between the joints of the measurement and of the model, NaN if they share too few. A camera is
        precise across its rays, much less along them: a distance that a wrong depth can explain counts less.

        :param measured: joints of the measurement (joints x 3)
        :param spread: their depth_spread()
        """
        if s_model.pose is not None:
            return self.median_joint_distance(s_model.pose, measured, spread + s_model.spread)
        # The model is new and not fitted yet: compare with the measurements the other cameras gave it in this step
        distances = [self.median_joint_distance(m[self.mapping,:], measured, spread + self.depth_spread(c, m[self.mapping,:]))
                     for m, c in zip(s_model.measurements, s_model.measurement_cameras)]
        return min((d for d in distances if not np.isnan(d)), default=np.nan)

    def depth_spread(self, camera, joints):
        """
        Covariance (3x3) of the position of a person due to the error on the distance from the camera, relative to the
        square of the other errors (see COMETH_DEPTH_TOLERANCE). Zero if the position of the camera is not known.
        """
        position = self.subscriber.camera_positions.get(camera)
        if position is None:
            return np.zeros((3,3))
        ray = joints[~np.isnan(joints[:,0])].mean(axis=0) - np.asarray(position, dtype=float)
        return GlobalOption.COMETH_DEPTH_TOLERANCE**2 * np.outer(ray, ray)

    def update_spread(self, s : DynamicSkeleton):
        """The model is the mean of its cameras: so is its error, and the errors of the cameras are independent."""
        s.spread = sum(self.depth_spread(c, s.pose) for c in s.cameras) / len(s.cameras)**2

    def confirm(self, s : DynamicSkeleton):
        """
        Decides whether a new model is a person, to publish it: at once if two cameras (confirm_cameras) agree, after
        COMETH_MIN_HITS steps in a row otherwise. False detections and wrong depths give people floating in the air or sunk into the
        floor: they are not believed. A confirmed model stays so, whatever its pose (a person may fall or lie down).
        """
        if s.confirmed or s.pose is None:
            return
        height = GlobalOption.ARROW_UP * s.pose[:,GlobalOption.HEIGHT_AXIS]
        pelvis = (height[self.LHIP] + height[self.RHIP]) / 2
        ankle = min(height[self.LANKLE], height[self.RANKLE])
        floating = pelvis > GlobalOption.COMETH_MAX_HEIGHT_PELVIS or ankle > GlobalOption.COMETH_MAX_HEIGHT_ANKLE
        plausible = not floating and pelvis > GlobalOption.COMETH_MIN_HEIGHT_PELVIS
        s.plausible_hits = s.plausible_hits + 1 if plausible else 0
        s.confirmed = (len(s.cameras) >= self.confirm_cameras and not floating) or s.plausible_hits >= GlobalOption.COMETH_MIN_HITS

    def remove_lost(self, now):
        """
        Forgets the models not seen for too long: the more often they have been seen, the longer they wait. A step slower
        than delta_time counts as one step, otherwise every new model would be lost before its second measurement.
        """
        step = max(self.delta_time, now - self.last_step) if self.last_step else self.delta_time
        self.last_step = now
        self.dynamic_skeletons = [s for s in self.dynamic_skeletons
                                  if now - s.timestamp <= min(max(s.hits*self.delta_time, step), self.timeout)]

    def merge_duplicates(self):
        """
        Two models closer than COMETH_MERGE_DISTANCE are the same person, unless a camera measured both of them in
        this step and they are not in the same place (COMETH_SAME_DISTANCE). The confirmed one stays, or the oldest.
        """
        def same_person(s, k):
            if s.cameras & k.cameras:
                return self.median_joint_distance(s.pose, k.pose) < GlobalOption.COMETH_SAME_DISTANCE
            return self.median_joint_distance(s.pose, k.pose, s.spread + k.spread) < GlobalOption.COMETH_MERGE_DISTANCE

        kept = []
        for s in sorted(self.dynamic_skeletons, key=lambda s: (not s.confirmed, s.name)):
            if s.pose is not None and any(same_person(s, k) for k in kept if k.pose is not None):
                log.d(f"Model {s.name} removed: duplicate")
                continue
            kept.append(s)
        self.dynamic_skeletons = sorted(kept, key=lambda s: s.name)

    @staticmethod
    def remove_disagreeing(mat, pos):
        """
        Sets to NaN, in place, the joints on which a camera disagrees with the others: far from their median with three
        or more cameras; with two cameras far from each other, the one farther from the current model.

        :param mat: measurements (cameras x joints x 3)
        :param pos: joints of the model (joints x 3)
        """
        limit = GlobalOption.COMETH_MAX_DISAGREEMENT
        for kp in range(mat.shape[1]):
            seen = np.where(~np.isnan(mat[:,kp,0]))[0]
            if len(seen) >= 3:
                d = np.linalg.norm(mat[seen,kp] - np.median(mat[seen,kp], axis=0), axis=1)
                mat[seen[d > max(limit, 1.5*np.median(d))],kp] = np.nan
            elif len(seen) == 2 and np.linalg.norm(mat[seen[0],kp] - mat[seen[1],kp]) > 2*limit:
                mat[seen[np.argmax(np.linalg.norm(mat[seen,kp] - pos[kp], axis=1))],kp] = np.nan

    @staticmethod
    def median_joint_distance(A, B, spread=None, min_joints=3):
        """With a spread (3x3), the distances along its directions are divided by sqrt(1 + spread)."""
        d = A - B
        d = np.sqrt((d**2).sum(axis=1) if spread is None else ((d @ np.linalg.inv(np.eye(3) + spread)) * d).sum(axis=1))
        d = d[~np.isnan(d)]
        return float(np.median(d)) if len(d) >= min_joints else np.nan
