from .constant import *

MINIMUM_POINTS_SKELETON = 6
MINIMUM_POINTS_INSIDE_BOX = 1


INVALID_JOINTS = (
    Joints.NOSE,
    Joints.LEFT_EAR,
    Joints.RIGHT_EAR,
    # Joints.LEFT_SHOULDER,
    # Joints.RIGHT_SHOULDER,
    # Joints.LEFT_ELBOW,
    # Joints.RIGHT_ELBOW,
    # Joints.LEFT_WRIST,
    # Joints.RIGHT_WRIST,
    # Joints.LEFT_HIP,
    # Joints.RIGHT_HIP,
    # Joints.LEFT_KNEE,
    # Joints.RIGHT_KNEE,
    # Joints.LEFT_ANKLE,
    # Joints.RIGHT_ANKLE,
    # Joints.NECK,
    # Joints.CHEST,
    # Joints.MID_HIP
)

class SpatialFusion:
    """Options for spatial fusion"""
    max_distance_from_center = 2

    MODE="custom"
    MAX_DISTANCE_TO_AGGREGATE = 1.5

    USE_PARTIAL_JOINTS_FOR_FUSION=True
    PARTIAL_JOINTS = (
        Joints.LEFT_SHOULDER,
        Joints.RIGHT_SHOULDER,
        Joints.RIGHT_HIP,
        Joints.LEFT_HIP,
        # Joints.MID_HIP,
    )

class TemporalFusion:
    ENABLE = False
    # Cost of non assigning a person: the lower, the more probable person will not be detected
    COST_OF_NON_ASSIGNMENT = 1
    # if not visible for X instant, delete the track
    THRESHOLD_INVISIBLE_FOR_TOO_LONG = 10
    # activate the heuristic only after X frames
    THRESHOLD_AGE = 8
    # this is the heuristic (visible 80% of the time)
    TRESHOLD_VISIBLE = 0.8
    # show skeleton only if there is the track for at least these frames!
    MINIMUM_AGE = 8

    # wether to use FLK or not
    USE_FLK = False
    # exponential moving average filter for skeleton. 1 means 100% detection
    EMA_POWER = 0.8


# COMETH OPTIONS
MINIMUN_HEIGHT_ANKLE = -999999#-0.1 in ICE Lab
MAXIMUM_HEIGHT_ANKLE = 9999999#0.9 in ICE Lab
MAXIMUM_VELOCITY = 5.0 # None in ICE Lab
LSA_TRESHOLD = 1
SMOOTHING_FACTOR = 0.001
COMETH_DELTA_TIME = 33 # s
COMETH_TIMEOUT = 500 # ms
