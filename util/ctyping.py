#!/usr/bin/env python3

IS_PYTHON_311 = False
import sys
if sys.version_info[1] >= 11:
    IS_PYTHON_311 = True

from typing import Dict, List, Tuple, Any, Literal, Annotated, TypeVar, Type, TypedDict
if IS_PYTHON_311:
    from typing import Self
else:
    Self = TypeVar('Self')

import numpy.typing as npt
import numpy as np
import typing
import math
from . import GlobalOption


Joint = List[float]
PersonArray = List[Joint]
PersonNP = Annotated[npt.NDArray[np.float64], Literal[18, 3]]

PeopleArray = List[PersonArray]
PeopleNP = npt.NDArray[np.float64]

PersonOrPeopleNP=TypeVar('PersonOrPeopleNP', PersonNP, PeopleNP)

Message = Dict[str, Any]
Queue = List[Message]
Queues = Dict[Tuple[str,int], Queue]
# Queues = List[Queue]

def valid_point_from_message(points: List):
    # a point coming from the message
    # it must have [x, y, z] in the first 3 positions.
    # can be more because of debug. Assure the number are valid!
    is_valid = True
    is_valid = is_valid and len(points) >= 3 # -> has enough point
    is_valid = is_valid and all([v is not None for v in points[:3]]) # -> valid value
    is_valid = is_valid and all([math.isfinite(v) for v in points[:3]]) # -> check if not nan or inifinity
    return is_valid

class SkeletonSingle:
    def __init__(self, skeleton: PersonNP, queues:List[int], queues_s:List[str]):
        self.person = skeleton
        # this is a temporary fix because an error on the republisher 2.5D
        if self.person.shape[0] > 18:
            self.person = self.person[:18,:]
        elif self.person.shape[0] < 18:
            padding = np.full((18 - self.person.shape[0], self.person.shape[1]), np.nan)
            self.person = np.concatenate((self.person, padding), axis=0)
        self.person[GlobalOption.INVALID_JOINTS, :] = np.nan
        self.queues = queues
        self.queues_s = queues_s

        # valid if at least one point!
        self.valid = not all(np.ravel(np.isnan(skeleton)).tolist())

    def check_valid(self, min_points):
        return True
        # from 18x3 to 18x1, then count the non-nan value
        self.valid = sum(~np.isnan(self.person).any(axis=-1)) >= min_points
        return self.valid

    @staticmethod
    def from_list_multiple(skeletons: List[Tuple[PersonArray,List[int],List[str]]]) -> List['SkeletonSingle']:
        arr = []
        try:
            arr = [SkeletonSingle(
                    np.array([e[:3] if len(e) > 0 else [np.nan] * 3 for e in obj]),
                    queue,
                    queue_s)
                    for (obj, queue, queue_s) in skeletons]
            return arr
        except Exception as exc:
            print("serious error here! Skeleton:")
            print(skeletons)
            print(arr)
            raise exc
    @staticmethod
    def from_list(skeleton: PersonArray, queues: List[int], queues_s: List[str]) -> 'SkeletonSingle':
        try:
            # print("SKELETON IN INPUT!")
            # print("shall become:")
            # for e in skeleton:
            #     if valid_point_from_message(e):
            #         print('VALID:')
            #     else:
            #         print('NOT VALID')
            #     print(e)
            # # [e[:3] if valid_point_from_message(e) else [np.nan] * 3 for e in skeleton]
            # input: NxM.
            return SkeletonSingle(
                    np.array([e[:3] if valid_point_from_message(e) else [np.nan] * 3 for e in skeleton]),
                    queues,
                    queues_s)
        except Exception as exc:
            print("serious error here! Skeleton:")
            print(skeleton)
            raise exc

People=List[SkeletonSingle]
T=TypeVar('T')
TNP=TypeVar('TNP', bound=np.generic, covariant=True)
Array1=Annotated[npt.NDArray[TNP], Literal[18, 3]]

class SingleAggregatedPerson(TypedDict, total=False):
    keypoints: List[List[float]]
    body_id: str

class AggregatorData(TypedDict, total=False):
    timestamp : int
    con : List[SingleAggregatedPerson]
    frame_ids: List[int]
