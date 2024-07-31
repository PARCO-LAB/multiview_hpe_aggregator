
from abc import ABC, abstractmethod
import math
from typing import Generic, Tuple, TypeVar, Union, Any, List, Optional, TypedDict
from numpy import floating as npfloat

from util.ctyping import SingleAggregatedPerson as Detection


Joint2D = Optional[Tuple[float, float, float]]
class Joint2DFrame(TypedDict, total=False):
    nose: Joint2D
    left_eye: Joint2D
    right_eye: Joint2D
    left_ear: Joint2D
    right_ear: Joint2D
    left_shoulder: Joint2D
    right_shoulder: Joint2D
    left_elbow: Joint2D
    right_elbow: Joint2D
    left_wrist: Joint2D
    right_wrist: Joint2D
    left_hip: Joint2D
    right_hip: Joint2D
    left_knee: Joint2D
    right_knee: Joint2D
    left_ankle: Joint2D
    right_ankle: Joint2D
    neck: Joint2D

Joint3D = Optional[Tuple[float, float, float, float, float, float, float]]
class Joint3DFrame(TypedDict, total=False):
    nose: Joint3D
    left_eye: Joint3D
    right_eye: Joint3D
    left_ear: Joint3D
    right_ear: Joint3D
    left_shoulder: Joint3D
    right_shoulder: Joint3D
    left_elbow: Joint3D
    right_elbow: Joint3D
    left_wrist: Joint3D
    right_wrist: Joint3D
    left_hip: Joint3D
    right_hip: Joint3D
    left_knee: Joint3D
    right_knee: Joint3D
    left_ankle: Joint3D
    right_ankle: Joint3D
    neck: Joint3D

class Frame(TypedDict):
    continuousState: List[List[List[float]]] # List of person (N x 12 x 3) usually
    frame_id: int
    timestamp: int
    # timestamp_pub: int
    kp2d : List[Joint2DFrame]
    kp3d : List[Joint3DFrame]

# class Detection(TypedDict):
#     continuousState: List[List[float]] # a person is (12 x 3) usually
#     body_id: str

def frame2detections(f: Frame) -> List[Detection]:
    d = [
        {
            "continuousState": f["continuousState"][i],
            "kp2d": f["kp2d"][i],
            "kp3d": f["kp3d"][i]
        } for i in range(len(f['continuousState']))
    ]
    return d #type: ignore


# JointFrame = Union[Joint2DFrame, Joint3DFrame]
JointFrame = Joint3DFrame

class TrackFrame(TypedDict):
    id: int
    keypoints: JointFrame


class FillStrategy:
    @abstractmethod
    def next(self, current_value: Union[float, npfloat]) -> Union[float, npfloat]: ...
    @abstractmethod
    def should_filter(self): ...
    @abstractmethod
    def blueprint(self) -> 'FillStrategy': ...

FilterValueType = TypeVar("FilterValueType", Detection, float)

class Filter(ABC):
    fill_strategy: FillStrategy
    def __init__(self, strategy: FillStrategy):
        self.fill_strategy = strategy
    
    # @abstractmethod
    def __call__(self, x: FilterValueType) -> FilterValueType:
        return self.process(x)
    @abstractmethod
    def process(self, x: FilterValueType) -> FilterValueType: ...
    @abstractmethod
    def blueprint(self) -> 'Filter': ...

### Factory builder
T = TypeVar('T')
class Factory(ABC, Generic[T]):
    @abstractmethod
    def create(self) -> T: ...

class FilterFactory(Factory[Filter]): ...
class FillStrategyFactory(Factory[FillStrategy]):...
