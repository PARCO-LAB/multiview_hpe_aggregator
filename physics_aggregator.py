import logging
from logging import DEBUG
from communication.simple_json_communication import BasicJsonCommunication
from core import Aggregator
from BiomechanicalModel import DynamicSkeleton, Skeleton
from util import Log, KEY_MESSAGE
from skeleton import Skeleton as Skeleton_agg
import numpy as np

log = Log(__name__, enable_console=True, enable_file=False)

class DynamicAggregator(Aggregator):
    
    def __init__(self, subscriber: BasicJsonCommunication, step=None, window=None, single_person=False, publisher: BasicJsonCommunication | None = None, debug=True, log_lvl=logging.DEBUG):
        super().__init__(subscriber, step, window, single_person, publisher, debug, log_lvl)
        print("eccomi")
    
    ii = 0
    def _getDataCustom(self):
        self.ii = self.ii + 1
        
        subscriber_data = self.subscriber.get_skeletons_interval(self.curr_time, self.window_to_select)
        # subscriber_data is a dict with association topic:skeletons[]
        curr_time_data = subscriber_data

        # if no data retrieved, assume there is no data, to halt the program
        if len(curr_time_data) == 0:
            return None

        timestamps = self.get_timestamps(curr_time_data)
        frame_ids = self.get_frame_ids(curr_time_data)
        skeletons = self.get_skeletons(curr_time_data)
        log.i(f"==== {len(timestamps)} frames ==== : Aggregation time step {self.curr_time} extracted: {timestamps}")
        
        if(len(timestamps) == 0):
            # no detections available, it means no information from cameras.
            #  Since the time advancement RELIES on cam data, let's just
            # preten we have a bad wakeup call, and do nothing 
            return {}

        skeletons_np_squashed, skeletons_np_tosquash = Skeleton_agg.divide_single_and_multi(skeletons)
        skeletons_np_squashed = np.array([s.person for s in skeletons_np_squashed])
        skeletons_np = skeletons_np_tosquash
        camera_positions = np.array(list(self.subscriber.camera_positions.values()))
        
        print(skeletons)
        exit()
        
        # spatial_fusion = SpatialFusion.run(skeletons_np, camera_positions, mode=GlobalOption.SpatialFusion.MODE)
        if(len(skeletons_np_squashed) == 0):
            skeletons_np_squashed = np.empty(shape=[0, 18, 3])
        if(len(spatial_fusion) == 0):
            spatial_fusion = np.empty(shape=[0, 18, 3])
        else:
            spatial_fusion = np.array([s.person for s in spatial_fusion])
        spatial_fusion = np.append(spatial_fusion, skeletons_np_squashed, axis=0)
        
        fusion = [{'keypoints': sk.tolist(), 'body_id':idx} for idx, sk in enumerate(spatial_fusion)]

        curr_data = {KEY_MESSAGE: max(timestamps), "con": fusion, "frame_ids": frame_ids}
        return curr_data
