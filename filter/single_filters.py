
from typing import List
from ._base_types import Detection
from . import Filter, FilterFactory
import math

class SkeletonFilterBase(Filter):
    filter_list: List[Filter]
    filter_factory: FilterFactory
    skeleton_size: int

    def __init__(self, filter_factory: FilterFactory, skeleton_size: int) -> None:
        self.filter_factory = filter_factory
        self.filter_list = []
        self.skeleton_size = skeleton_size

        for i in range(self.skeleton_size*3):
            self.filter_list.append(filter_factory.create())
    
    def process(self, detection: Detection) -> Detection:
        f: Detection = {
            "continuousState": [[math.nan for i in range(3)] for j in range(20)],
            "kp2d": detection["kp2d"],
            "kp3d": {}
        }
        for joint_idx in range(self.skeleton_size):
            for coord in range(3):
                if len(detection["continuousState"][joint_idx]) > 0:
                    f["continuousState"][joint_idx][coord] = detection["continuousState"][joint_idx][coord]
                # use the normal float (not npt.floating)
                f["continuousState"][joint_idx][coord] = float(self.filter_list[joint_idx*3+coord](f["continuousState"][joint_idx][coord]))
        return f
    
    def blueprint(self) -> Filter:
        return SkeletonFilterBase(self.filter_factory, self.skeleton_size)