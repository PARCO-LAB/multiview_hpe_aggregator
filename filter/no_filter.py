
from typing import List
from ._base_types import Detection
from . import Filter, FilterFactory
import math

class NoFilter(Filter):
    filter_list: List[Filter]
    filter_factory: FilterFactory
    skeleton_size: int

    def __init__(self) -> None:
        pass
    
    def process(self, detection: Detection) -> Detection:
        f: Detection = {
            # "continuousState": [[math.nan for i in range(3)] for j in range(18)],
            "continuousState": detection["continuousState"],
            "kp2d": detection["kp2d"],
            "kp3d": {}
        }
        return f
    
    def blueprint(self) -> Filter:
        return NoFilter()