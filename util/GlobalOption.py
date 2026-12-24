from .constant import *

MINIMUM_POINTS_SKELETON = 6
MINIMUM_POINTS_INSIDE_BOX = 1


# the ICE mapping is -2 index behind because conventions missing l/r eyes
LANKLE_IDX=-1 # ICE Lab 13
RANKLE_IDX=-2 # ICE Lab 14

ARROW_UP = 1       # 1 if the height axis is pointing UP, -1 if the height axis is pointing DOWN
HEIGHT_AXIS = 2    # 0 for X, 1 for Y, 2 for Z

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
# MINIMUN_HEIGHT_ANKLE = -999999 #-0.1 in ICE Lab
# MAXIMUM_HEIGHT_ANKLE = 9999999 #0.9 in ICE Lab
MINIMUN_HEIGHT_ANKLE = -0.1 #in ICE Lab
MAXIMUM_HEIGHT_ANKLE = 0.9  #in ICE Lab

MAXIMUM_VELOCITY = 5.0 # None in ICE Lab
LSA_TRESHOLD = 0.5 # m, median joint distance to assign a measurement to a model
COMETH_DEPTH_TOLERANCE = 0.5 # 1/m, how much less a distance along the ray of a camera counts, per metre from the camera (0: never)
COMETH_DELTA_TIME = 100 # ms
COMETH_TIMEOUT = 500 # ms
COMETH_MIN_HITS = 3 # plausible steps in a row to publish a new model seen by one camera only (two cameras: at once)
# Heights above the floor (m) of a plausible new person. They only decide when a model starts to be published
COMETH_MIN_HEIGHT_PELVIS = 0.35 # one camera only: with two, a person already crouching or sitting on the floor is accepted
COMETH_MAX_HEIGHT_PELVIS = 1.25
COMETH_MAX_HEIGHT_ANKLE = 0.5   # of the lower ankle
COMETH_MERGE_DISTANCE = 0.25 # m, median joint distance under which two models are the same person
COMETH_PRIOR = "" # file with the prior on the joint angles (COMETH: pose_prior.py). With it, mapIK replaces qpIK
COMETH_LIMITS = "" # file with the joint limits that depend on each other (COMETH: joint_limits.py), only with the prior
COMETH_NETWORK = "" # file with the network that guesses the keypoints nobody sees (COMETH: hidden_keypoints.py), only with the prior
COMETH_FLOOR_MARGIN = 0.05 # m, how far below the floor the IK may put a joint (inf: no floor); it covers the calibration errors
COMETH_SAME_DISTANCE = 0.1 # m, the same, even if one camera measured both: it detected the person twice
# 2D input (ray_aggregator.py)
COMETH_RAY_DISTANCE = 0.25 # m, median distance of the joints of a model from the rays of a person to assign it
COMETH_RAY_TOLERANCE = 0.1 # m, uncertainty of a model above which its distances from the rays count less
COMETH_RAY_SINGLE = False # new people also from one camera, placed where their feet meet the floor: rough, 20-30 cm off
COMETH_RAY_MATCH = 0.1 # m, median distance between the rays of two cameras to be the same new person
COMETH_MAX_DISAGREEMENT = 0.15 # m, distance of a joint from the median of the cameras to discard it
