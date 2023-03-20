import os
import json
import argparse
import configparser
import logging

import sys
# HORRIBLE HACK, but need to get modules to work
sys.path.insert(1, os.path.join(sys.path[0], '..'))
from communication import JsonCommunication, KafkaCommunication, MqttCommunication
from util import Log

import time

def current_milli_time():
    return round(time.time() * 1000)

log = Log(__name__, enable_console=True, enable_file=False)

parser = argparse.ArgumentParser(description="JSON Aggregator", epilog="Mirco De Marchi & Michele Boldo")
parser.add_argument("--sources",
                    "-s",
                    dest="sources",
                    required=True,
                    nargs='+',
                    help="path to the camera sources json")
parser.add_argument("--topics",
                    "-t",
                    dest="topics",
                    required=True,
                    nargs='+',
                    help="A MATCHING array to publish the files")
parser.add_argument("--singlep",
                    dest="singlep",
                    action="store_true",
                    help="Device name")
parser.add_argument("--loop",
                    dest="loop",
                    default=False,
                    action="store_true",
                    help="Should be publish in a loop (with 1 sec delay)")
parser.add_argument("--log",
                    "-l",
                    dest="log_lvl",
                    required=False,
                    help="log level of the project: DEBUG, INFO, WARNING, ERROR, FATAL",
                    default="DEBUG")
parser.add_argument("--multiplier",
                    "-m",
                    required=False,
                    default=1,
                    type=float,
                    help="the simulation time. 2 means the simulation will go 2x w.r.t input")
parser.add_argument("--config",
                    "-c",
                    dest="config_file",
                    required=False,
                    help="path to configuration file with all settings",
                    default="defconfig.ini")
parser.add_argument("--publisher",
                    "-pub",
                    dest="publisher",
                    required=False,
                    help="A string between: [\"mqtt\", \"kafka\", \"none\"]",
                    default="none")
parser.add_argument("--extrinsic",
        help="The extrinsic to publish rototranslation information ",
        required=False)
parser.add_argument("--intrinsic",
        help="The intrinsic to publish 2.5D information ",
        required=False)
args = parser.parse_args()

import numpy as np
extrinsic = np.eye(4)
if(args.extrinsic is not None):
    # extrinsic = np.linalg.inv(np.genfromtxt(args.extrinsic, delimiter=","))
    extrinsic = np.genfromtxt(args.extrinsic, delimiter=",")
intrinsic = None
Kinv = None
if(args.intrinsic is not None):
    intrinsic = np.genfromtxt(args.intrinsic, delimiter=",")
    Kinv = np.linalg.inv(intrinsic)


def get_rt_gravity(extrinsics):
    gravity_world = np.array([0,0,-1])
    a = np.matmul(extrinsics[0:3,0:3], gravity_world)
    acc = a
    acc_versor = acc/np.linalg.norm(acc)

    gravity_versor = np.array([0, -1, 0])
    # get the rotation matrix
    # https://math.stackexchange.com/questions/180418/calculate-rotation-matrix-to-align-vector-a-to-vector-b-in-3d/897677
    a = gravity_versor
    b = acc_versor

    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = np.dot(a, b)
    vx = np.array([[0, -v[2], v[1]],
                    [v[2], 0, -v[0]],
                    [-v[1], v[0], 0]])
    rotm = np.identity(3) + vx + np.dot(vx, vx)*1/(1+c)
    
    from scipy.spatial.transform import Rotation as R

    # rot_matrix : R = R.from_dcm(rotm)
    rot_matrix : R = R.from_matrix(rotm)
    [yaw, pitch, roll] = rot_matrix.as_euler('yxz', degrees=True)
    # pitch = -pitch
    roll = -roll
    rr = extrinsic.copy()
    rr[0:3,0:3] = rotm
    return rr


import statistics
def person_to_array(person, extrinsics):
    # Go with format "continuousState"

    HUMAN_PARTS = ["nose", "left_ear", "right_ear", 
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", 
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
    "right_knee", "left_ankle", "right_ankle", "neck"]

    m = get_rt_gravity(extrinsics)
    m[0:3,3] = 0
    person_out = []

    depths = []
    for h in HUMAN_PARTS:
        try:
            joint = person[h]
            
            point = joint[0:3]
            B = np.array([point[0], point[1], point[2], 1])
            P = np.matmul(m,B)

            depths.append(P[2])
        except:
            pass

    pivot_point = None
    # option 1: pivot point is the mid hip (or, in order, right and left)
    def get_p(d, key):
        try:
            return d[key][0:3]
        except KeyError as e:
            return None
    pivot_point = None
    left_hip  = get_p(person, "left_hip")
    if left_hip is not None:
        pivot_point = left_hip
    right_hip = get_p(person, "right_hip")
    if right_hip is not None:
        pivot_point = right_hip
    if left_hip is not None and right_hip is not None:
        pivot_point = [(a+b)/2 for a,b in zip(left_hip, right_hip)]
    
    if pivot_point is None:
        left_shoulder  = get_p(person, "left_shoulder")
        if left_shoulder is not None:
            pivot_point = left_shoulder
        right_shoulder = get_p(person, "right_shoulder")
        if right_shoulder is not None:
            pivot_point = right_shoulder
        if left_shoulder is not None and right_shoulder is not None:
            pivot_point = [(a+b)/2 for a,b in zip(left_shoulder, right_shoulder)]
    
    if pivot_point is None:
        # no hip and no shoulder. What are we looking at?? Just in case, get the centroid
        pivot_point = [ statistics.median([person[h][i] for h in person]) for i in range(3)]
    if pivot_point is not None:
        pivot_point = np.array(pivot_point)

    for h in HUMAN_PARTS:
        try:
            joint = person[h]
            
            point = joint[0:3]

            # The starting point in camera space
            P = np.array([point[0], point[1], point[2], 1])

            # The code below should be made using simpler geometric transformations,
            # since it is "simply" a depth lookup due the camera orientation with varying application distance.
            # However, since I cannot visualize clearly how to do it, this is another way to do the
            # same thing. Basically, it flatten the skeleton in the camera space, it applies a rotation to 
            # find the correct plane, and the it uses that depth to perform another deprojection.
            # A working hack due to timeline

            # project everything in fixed distance from camera
            pp = np.array([joint[3], joint[4], 1])
            depth_to_mult = pivot_point[2]
            P = np.matmul(Kinv, pp) * depth_to_mult
            P = np.hstack([P, 1])
            
            # now, the point is in plane with the camera.
            # Tilt skeleton so we match the camera orientation: we will have
            # the skeleton *ROTATED* in the right plane

            # Rotate in function of the pivot
            Tforward = np.eye(4)
            Tforward[0:3, 3] = -pivot_point
            TF = Tforward
            TF = np.matmul(np.linalg.inv(m), Tforward)
            P = np.matmul(TF,P)
            # due the pivotal point translation, Z=0 is our plane
            P[2] = 0
            # roto-translates back
            P = np.matmul(np.linalg.inv(TF),P)

            # actual 2.5D transformation: redo the deprojection with the correct depth
            depth_to_mult = P[2]
            P = np.matmul(Kinv, pp) * depth_to_mult
            P = np.hstack([P, 1])
            # 
            # transform the point in the world space
            P = np.matmul(extrinsic,P)

            joint[0] = P[0]
            joint[1] = P[1]
            joint[2] = P[2]

        except Exception as e:
            print(e)
            joint = []
        if len(joint) < 3:
            # a null joint
            joint = [None, None, None]
        # get the 3D point
        person_out.append(joint)
    # add the two missing points
    def avg(p1, p2):
        if p1 is None or p2 is None:
            return None
        return (p1+p2)/2
    # mid shoulder
    person_out.append([avg(person_out[3][k], person_out[4][k]) for k in range(3)])
    # mid hip
    person_out.append([avg(person_out[9][k], person_out[10][k]) for k in range(3)])
    
    return person_out

def people_to_array(m, extrinsic):
    people = []
    for person in m:
        people.append(person_to_array(person, extrinsic))
    return people

def main():
    # Handle args
    log_lvl = getattr(logging, args.log_lvl.upper(), logging.DEBUG)
    log.set_level(log_lvl)
    config_file = os.path.join(os.path.dirname(__file__), args.config_file)
    if not os.path.exists(config_file):
        log.f("Configuration file do not find, exit")
        return

    # Handle config
    config = configparser.ConfigParser(allow_no_value=True)
    config.read(config_file)

    # Init communication
    communication = None
    communication_class = None
    if args.publisher == "kafka":
        communication_class = KafkaCommunication
    elif args.publisher == "mqtt":
        communication_class = MqttCommunication
    
    def get_auth(obj):
        try:
            auth = obj["auth"]
            auth = not ( auth.lower() == 'false' or auth == '0' ) 
        except:
            auth = True
        return auth
    if communication_class is not None:
        communication = communication_class(
            None,
            config["PUBLISH-COMMUNICATION"]["broker-ip"],
            config["PUBLISH-COMMUNICATION"].getint("port"),
            get_auth(config["PUBLISH-COMMUNICATION"]),
            config["PUBLISH-COMMUNICATION"]["clientid"],
            config["PUBLISH-COMMUNICATION"]["username"],
            config["PUBLISH-COMMUNICATION"]["password"],
            config["PUBLISH-COMMUNICATION"]["topic"] or "/aggregator",
            config["GENERAL"].getboolean("debug"),
            log_lvl=log_lvl
        )

    # loop for the publishing
    messages = []
    for topic, file in zip(args.topics, args.sources):
        with open(file, 'r') as fd:
            j = []
            for line in fd:
                current_line = json.loads(line)
                # go into milliseconds
                current_line["timestamp"] /= 1000000
                messages.append({
                    "topic": topic,
                    "data": current_line
                })
                j.append(current_line)
            # j = json.load(fd)

    # we have all the messages, sort by timestamp for the subsequent publishing phase
    messages = sorted(messages, key=lambda x: x["data"]["timestamp"]) 
    # messages = messages[int(len(messages)*0.9):]
    # messages = messages[888:889]

    start_time = messages[0]["data"]["timestamp"]

    while True:
        simulation_time_multiplier = args.multiplier
        start_time_simulation = current_milli_time()

        # only the last 10%
        for m in messages:
            # wait until enough time has passed consider time dilation
            m = json.loads(json.dumps(m))
            delta_to_reach = m["data"]["timestamp"] - start_time
            while (current_milli_time() - start_time_simulation)*simulation_time_multiplier < delta_to_reach:
                # not enough time is passed!
                time.sleep(0.005)
            # now we can safely publish
            d = people_to_array(m['data']['people'], extrinsic)
            msg = {
                'continuousState': d,
                'frame_id': m['data']['i'],
                'timestamp': m['data']['timestamp'],
                'timestamp_pub': m['data']['timestamp']
            }
            communication.publish_with_topic(m['topic'], msg)
        if args.loop:
            time.sleep(1)
        else:
            break
    
if __name__ == '__main__':
    main()
