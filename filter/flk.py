

from collections import deque
from typing import Any, List, Optional, Union

from .fillstrategy import FillStrategyUpTo

from ._base_types import Filter, FilterFactory, FillStrategy, FillStrategyFactory, Detection
import numpy as np
import numpy.typing as npt

import scipy.signal as signal
from FLK import FLK
import math

class FLKFilter(Filter):
    flk: FLK
    _xs: deque
    skeleton_size: int

    fs: int
    enable_lowpass_filter: bool=True
    enable_bones:bool=True
    ema_filter_value:float=0.5

    track_id: Optional[str]

    def __init__(self, fs: int, enable_lowpass_filter=True,enable_bones=True,ema_filter_value=0.8, skeleton_size=18):
        """Initialize live filter based on difference equation.

        Args:
            b (array-like): numerator coefficients obtained from scipy.
            a (array-like): denominator coefficients obtained from scipy.
        """
        super().__init__(FillStrategyUpTo())
    
        self.fs = fs
        self.enable_lowpass_filter = enable_lowpass_filter
        self.enable_bones = enable_bones
        self.ema_filter_value = ema_filter_value
        self.skeleton_size = skeleton_size
        self.flk = self._create()
    
    def blueprint(self) -> 'FLKFilter':
        return FLKFilter(self.fs, self.enable_lowpass_filter, self.enable_bones, self.ema_filter_value, self.skeleton_size)
    
    def _create(self) -> FLK:
        if self.skeleton_size == 12:
            labels = ['LShoulder','RShoulder','LElbow','RElbow','LWrist','RWrist','LHip','RHip','LKnee','RKnee','LAnkle','RAnkle']
        elif self.skeleton_size == 18:
            labels = ["nose", "left_ear", "right_ear", 'LShoulder','RShoulder','LElbow','RElbow','LWrist',
                      'RWrist','LHip','RHip','LKnee','RKnee','LAnkle','RAnkle', 'neck', 'mid_shoulder', 'mid_hip']
        else:
            raise NotImplementedError("Shape is not 12 (ParcoPose) or 18 (trtpose, continuousState)")
        return FLK(fs=self.fs, skeleton=np.array([[np.nan for coord in range(3)] for joints in range(self.skeleton_size)]),
                       keypoints=labels,latency=0,num_dimension=3,enable_lowpass_filter=self.enable_lowpass_filter,
                       enable_bones=self.enable_bones,ema_filter_value=self.ema_filter_value)
        

    def process(self, detection: Detection) -> Detection:
        """
        Base class for live filters.
        """
        joint_size = len(detection["keypoints"])
        f: Detection = {
            "keypoints": [[math.nan for i in range(3)] for j in range(joint_size)],
            "body_id": detection['body_id']
        }
        for joint_idx in range(joint_size):
            for coord in range(3):
                if len(detection["keypoints"][joint_idx]) > 0:
                    f["keypoints"][joint_idx][coord] = detection["keypoints"][joint_idx][coord]
        f["keypoints"] = self.flk.correct_np(np.array(f['keypoints'])).tolist()
        return f
    

class FLKFilterFactory(FilterFactory):
    fs: int
    enable_lowpass_filter: bool
    enable_bones: bool
    ema_filter_value: float
    skeleton_size: int

    def __init__(self, fs: int, enable_lowpass_filter=True,enable_bones=True,ema_filter_value=0.5, skeleton_size: int=18):
        self.fs = fs
        self.enable_lowpass_filter = enable_lowpass_filter
        self.enable_bones = enable_bones
        self.ema_filter_value = ema_filter_value
        self.skeleton_size = skeleton_size

    def create(self) -> Filter:
        labels = ['LShoulder','RShoulder','LElbow','RElbow','LWrist','RWrist','LHip','RHip','LKnee','RKnee','LAnkle','RAnkle']
        labels.extend(['' for i in range(20-len(labels))]) # extend to 20-dimensionality
        return FLKFilter(self.fs, self.enable_lowpass_filter, self.enable_bones, self.ema_filter_value, self.skeleton_size)