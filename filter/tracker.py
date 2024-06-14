from collections import deque
from typing import Any, Dict, List, Optional
from collections.abc import Callable
import numpy as np
from copy import deepcopy
from scipy.optimize import linear_sum_assignment

from . import FilterFactory, Filter
from .flk import FLKFilterFactory, FLKFilter

from ._base_types import Detection, TrackFrame, JointFrame, Frame

class SimpleCostFunction:
    detection_threshold: float
    cost_treshold: float
    def __init__(self, detection_threshold=0.5, cost_threshold=1e9) -> None:
        super()

        self.cost_threshold = cost_threshold
        self.detection_threshold = detection_threshold
    
    def calculate_cost(self, keypoints1: JointFrame, keypoints2: JointFrame):
        common_human_parts = set(keypoints1.keys()) & set(keypoints2.keys())

        sum_dist = []
        for hp in common_human_parts:
            sum_dist.append(np.linalg.norm(np.array(keypoints1[hp]) - np.array(keypoints2[hp])))
        cost = float(np.mean(sum_dist)) if len(common_human_parts) > 0 else self.cost_threshold
        return cost # if cost < self.detection_threshold else self.cost_threshol

s = SimpleCostFunction()

class HungarianTracker:
    tracks: List[TrackFrame]
    tracks_queue: Dict[int, Any]
    cost_function : Callable[[JointFrame, JointFrame], float]

    def __init__(self, queue_length=30, cost_function : Callable[[JointFrame, JointFrame], float] = s.calculate_cost):
        self.tracks = []
        self.tracks_queue = {}
        self.cost_function = cost_function

    def get_next_track_id(self):
        current_track_ids = [e["id"] for e in self.tracks]
        i = 0
        while True:
            if i not in current_track_ids:
                return i
            i += 1


    def update_tracks(self, current_detections: List[JointFrame]):

        if not self.tracks:
            # Initialize tracks if no existing tracks
            self.tracks = [{"id": i, "keypoints": keypoints} for i, keypoints in enumerate(current_detections)]
            return deepcopy(self.tracks)

        # Create cost matrix for assignment
        cost_matrix = np.zeros((len(self.tracks), len(current_detections)))

        for i, track in enumerate(self.tracks):
            for j, detection in enumerate(current_detections):
                cost_matrix[i, j] = self.cost_function(track["keypoints"], detection)
        
        # Use Hungarian algorithm to find optimal assignment
        _row_ind, col_ind = linear_sum_assignment(cost_matrix)
        # "enforce" typing!
        row_ind: List[int] = _row_ind

        # Update tracks with assigned detections
        for i, track_index in enumerate(row_ind):
            self.tracks[track_index]["keypoints"] = current_detections[col_ind[i]]
            # if cost_matrix[track_index, col_ind[i]] < self.cost_threshold:
            #     self.tracks[track_index]["keypoints"] = current_detections[col_ind[i]]
        
        # Remove tracks without corresponding detections
        self.tracks = [track for i, track in enumerate(self.tracks) if i in row_ind]

        # Add unassigned detections as new tracks
        unassigned_detections = set(range(len(current_detections))) - set(col_ind)
        for index in unassigned_detections:
            self.tracks.append({"id": self.get_next_track_id(), "keypoints": current_detections[index]})

        return deepcopy(self.tracks)


    def update_queue(self):
        # Update track queue and new tracks
        for track in self.tracks:
            track_id = track["id"]
            if track_id not in self.tracks_queue:
                self.tracks_queue[track_id] = []

            self.tracks_queue[track_id].append(track["keypoints"])
            
        # Manage track without corresponding detection
        curr_track_ids = [track["id"] for track in self.tracks]
        for track_id in self.tracks_queue:
            if track_id not in curr_track_ids: 
                self.tracks_queue[track_id].append(None)

        # Remove tracks queue with all None
        none_track_ids = [
            all(e is None for e in self.tracks_queue[track_id]) 
            for track_id in self.tracks_queue]
        for track_id in none_track_ids: 
            del self.tracks_queue[track_id]

        return deepcopy(self.tracks_queue)

class PersonTrack:
    id: int
    person_filter: Filter
    # filter_list: List[SavGolFilter]
    detections: deque[Detection]
    age: int
    """ since how many frame we have seen this person """
    consecutive_not_detected: int
    """ consecutive frame number the person is predicted and not detected """

    def __init__(self, person_filter: Filter, id: int = 0) -> None:
        self.detections = deque()
        self.filter_list = []
        self.id = id

        self.person_filter = person_filter

    def add_detection(self, f: Detection) -> 'PersonTrack':
        self.detections.appendleft(f)
        return self
    
    def filter_detection(self) -> Detection:
        return self.person_filter(self.detections[0])
    
    def last_detection(self) -> Detection:
        return self.detections[0]
    
    def filter_sequence(self) -> List[Frame]:
        return []

class PersonTrackFactory:
    filter: Filter
    current_id: int
    def __init__(self, f: Filter) -> None:
        self.filter = f
        self.current_id = 0
    
    def create_track(self, id: Optional[int] = None) -> PersonTrack:
        if id is None:
            self.current_id = self.current_id + 1 
            id = self.current_id
        p = PersonTrack(self.filter.blueprint(), id)
        p.age = 1
        p.consecutive_not_detected = 0
        return p

class SimpleCostFunctionWithTrackInfo:
    detection_threshold: float
    cost_threshold: float
    def __init__(self, detection_threshold=0.5, cost_threshold=1e9) -> None:
        super()

        self.cost_threshold = cost_threshold
        self.detection_threshold = detection_threshold
    
    def calculate_cost(self, keypoints1: Detection, keypoints2: Detection):
        cost = 0 if keypoints1["body_id"] == keypoints2["body_id"] else self.cost_threshold
        return cost # if cost < self.detection_threshold else self.cost_threshol

s2 = SimpleCostFunctionWithTrackInfo()

class MaeveTracker:
    _tracks: List[PersonTrack]
    _tracks_queue: Dict[int, Any]
    _cost_function : Callable[[Detection, Detection], float]
    ptf: PersonTrackFactory

    MINIMUM_NOT_DETECTED: int = 10
    """ if a person is not seen for 10 frames, it is assumed lost """

    """Current track status"""
    def __init__(self, cost_function : Callable[[Detection, Detection], float] = s2.calculate_cost, ptf : PersonTrackFactory = PersonTrackFactory(FLKFilter(15))):
        self._tracks = []
        self._tracks_queue = {}
        self._cost_function = cost_function
        self.ptf = ptf

    def _get_next_track_id(self):
        current_track_ids = [e.id for e in self._tracks]
        i = 0
        while True:
            if i not in current_track_ids:
                return i
            i += 1

    def update_tracks(self, current_detections : List[Detection]) -> List[PersonTrack]:
        if not self._tracks:
            # Initialize tracks if no existing tracks
            self._tracks = [self.ptf.create_track().add_detection(d) for i, d in enumerate(current_detections)]
            return self._tracks

        # Create cost matrix for assignment
        cost_matrix = np.zeros((len(self._tracks), len(current_detections)))

        for i, track in enumerate(self._tracks):
            for j, detection in enumerate(current_detections):
                cost_matrix[i, j] = self._cost_function(track.last_detection(), detection)
        
        # Use Hungarian algorithm to find optimal assignment
        _row_ind = None
        col_ind = None
        _row_ind, col_ind = linear_sum_assignment(cost_matrix)
        # "enforce" typing!
        row_ind: List[int] = _row_ind

        # Update tracks with assigned detections
        for i, track_index in enumerate(row_ind):
            self._tracks[track_index].add_detection(current_detections[col_ind[i]])
            self._tracks[track_index].age += 1
            self._tracks[track_index].consecutive_not_detected = 0
            # if cost_matrix[track_index, col_ind[i]] < self.cost_threshold:
            #     self.tracks[track_index]["keypoints"] = current_detections[col_ind[i]]
        idx_not_found = [i for i in range(len(self._tracks)) if i not in row_ind]
        for i, track_index in enumerate(idx_not_found):
            self._tracks[track_index].age += 1
            self._tracks[track_index].consecutive_not_detected += 1
            
        # Remove tracks without corresponding detections for an amount of time
        # self._tracks = [track for i, track in enumerate(self._tracks) if i in row_ind]
        self._tracks = [track for i, track in enumerate(self._tracks) if
                            self._tracks[i].consecutive_not_detected <= self.MINIMUM_NOT_DETECTED]

        # Add unassigned detections as new tracks
        unassigned_detections = set(range(len(current_detections))) - set(col_ind)
        for index in unassigned_detections:
            d = current_detections[index]
            self._tracks.append(self.ptf.create_track().add_detection(d))
        
        return self._tracks