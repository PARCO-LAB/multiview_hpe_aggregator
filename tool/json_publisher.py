import os
import json
import argparse
import configparser
import logging

import sys
# HORRIBLE HACK, but need to get modules to work
sys.path.insert(1, os.path.join(sys.path[0], '..'))
from communication import KafkaCommunication, MqttCommunication
from util import Log

import time

def current_milli_time():
    return round(time.time() * 1000)

log = Log(__name__, enable_console=True, enable_file=False)

parser = argparse.ArgumentParser(description="JSON Republisher", epilog="Stefano Aldegheri")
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
                    default="ERROR")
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
parser.add_argument("--patch",
                    default=False,
                    action="store_true",
                    help="Patch the skeleton because the wrong format (ear included)")

parser.add_argument("--extrinsics",
        help="The extrinsic to publish rototranslation information ",
        nargs='+',
        required=False)
parser.add_argument("--intrinsics",
        help="The intrinsic to publish 2.5D information ",
        nargs='+',
        required=False)
parser.add_argument("--is25d",
        help="To do the 2.5D information (0 deactive, 1 acticvte)",
        nargs='+',
        type=int,
        required=False)
args = parser.parse_args()

import numpy as np

topic_params = {}

import statistics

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
    rr = extrinsics.copy()
    rr[0:3,0:3] = rotm
    return rr

def from_3d_to_25d(topic, joint_camera_space, pivot_point_camera_space, extrinsic, K, Kinv, stabilization_matrix):
    # The points are in world space!
    P = joint_camera_space
    
    # m = topic_params[topic]["stabilization_matric"]
    # The code below should be made using simpler geometric transformations,
    # since it is "simply" a depth lookup due the camera orientation with varying application distance.
    # However, since I cannot visualize clearly how to do it, this is another way to do the
    # same thing. Basically, it flatten the skeleton in the camera space, it applies a rotation to 
    # find the correct plane, and the it uses that depth to perform another deprojection.
    # A working hack due to timeline

    # project everything in fixed distance from camera
    
    # get the original 2D keypoints
    p2da = np.matmul(K,P[0:3])
    p2da = p2da / p2da[2] # projective transform
    pp = p2da
    # pivot_point[2] = 4 # fixed distance!
    depth_to_mult = pivot_point_camera_space[2]
    P = np.matmul(Kinv, pp) * depth_to_mult
    P = np.hstack([P, 1])

    # now, the point is in plane with the camera.
    # Tilt skeleton so we match the camera orientation: we will have
    # the skeleton *ROTATED* in the right plane

    Tforward = np.eye(4)
    Tforward[0:3, 3] = -pivot_point_camera_space
    TF = np.matmul(stabilization_matrix, Tforward)
    TF = np.matmul(-Tforward, TF)
    P = np.matmul(TF,P)
    # now, the P point has the correct depth, but NOT the correct x and y coordinate
    # actual 2.5D transformation: redo the deprojection, but with the correct depth!
    depth_to_mult = P[2]
    P = np.matmul(Kinv, pp) * depth_to_mult
    P = np.hstack([P, 1])
    
    # transform the point in the world space
    P = np.matmul(extrinsic,P)
    
    return P[:3]

def get_pivot(person):
    pivot_point = None
    # option 1: pivot point is the mid hip (or, in order, right and left)
    def get_p(d, key):
        try:
            KEYS = {
                "left_hip": 9,
                "right_hip": 10,
                "left_shoulder" : 3,
                "right_shoulder" : 4
            }
            # p = d[KEYS[key]][0:3]
            p = d[key][0:3]
            if any([j is None  for j in p]):
                p = None
            return p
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
        # no hip and no shoulder. What are we looking at?? Just in case, get the centroid
        try:
            pivot_point = [ statistics.median([h[i] for h in person.values() if h[i] is not None]) for i in range(3)]
        except statistics.StatisticsError as e:
            log.e("Person with probably no keypoint!")
            log.e(person)
            # raise(e)
            return None
        except Exception as e:
            log.e("Person skeleton full of None, no a single point valid!")
            log.e(person)
            log.e(get_p(person, "right_hip"))
            raise e
            return None
    return pivot_point

def person_to_array(topic: str, person_in, extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix):
    # Go with format "continuousState"
    HUMAN_PARTS = ["nose", "left_ear", "right_ear", 
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", 
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
    "right_knee", "left_ankle", "right_ankle", "neck"]

    # translate in camera space
    person_camera_space = json.loads(json.dumps(person_in))
    for h in HUMAN_PARTS:
        try:
            joint = person_camera_space[h]
            person_camera_space[h][0:3] = np.matmul(extrinsic_inv,np.hstack([joint[0:3], 1]))[0:3]
        except KeyError as e:
            pass
    pivot_point_camera_space = get_pivot(person_camera_space)
    if pivot_point_camera_space is None:
        return []
    pivot_point_camera_space = np.array(pivot_point_camera_space)
    
    person_out = []
    
    for h in HUMAN_PARTS:
        try:
            joint = person_in[h]
            joint_camera_space = person_camera_space[h]

            if topic_params[topic]["25d"]:
                try:
                    new_joint = from_3d_to_25d(topic, joint_camera_space, pivot_point_camera_space,
                                               extrinsic, K, Kinv, stabilization_matrix).tolist()
                    joint = new_joint
                except KeyError as e:
                    raise Exception(e)
            
            point = joint[0:3]
        except KeyError as e:
            # human part not present: empty joint!
            joint = []
            point = []
        except Exception as e:
            raise(e)
        
        if len(point) < 3:
            # a null joint
            point = [None, None, None]
        # get the 3D point
        person_out.append(point)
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

def people_to_array(topic:str, people_json):
    extrinsic = topic_params[topic]["extrinsic"]
    extrinsic_inv = topic_params[topic]["extrinsic_inv"]
    K = topic_params[topic]["K"]
    Kinv = topic_params[topic]["Kinv"]
    stabilization_matrix = topic_params[topic]["stabilization_matrix"]
    people = []

    for person in people_json:
        p = person_to_array(topic, person, extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix)
        if p is not None:
            people.append(p)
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
            config["PUBLISH-COMMUNICATION"]["clientid"] + '-test',
            config["PUBLISH-COMMUNICATION"]["username"],
            config["PUBLISH-COMMUNICATION"]["password"],
            config["PUBLISH-COMMUNICATION"]["topic"] or "/aggregator",
            config["GENERAL"].getboolean("debug"),
            log_lvl=log_lvl
        )

    # loop for the publishing
    messages = []
    extr = args.extrinsics
    
    if extr is None:
        extr = [None]*len(args.topics)
    intr = args.intrinsics
    if intr is None:
        intr = [None]*len(args.topics)
    is25d = args.is25d
    if is25d is None:
        is25d = [None]*len(args.topics)
    for topic, file, e, i, is25d_single in zip(args.topics, args.sources, extr, intr, is25d):
        topic_params[topic] = {}
        extrinsic = np.eye(4)
        extrinsic_inv = np.eye(4)
        if(e is not None and e != ''):
            extrinsic = np.genfromtxt(e, delimiter=",")
            extrinsic_inv = np.linalg.inv(extrinsic)

        K = np.eye(3)
        Kinv = np.eye(3)
        if(i is not None and i != ''):
            K = np.genfromtxt(i, delimiter=",")
            Kinv = np.linalg.inv(K)

        m = get_rt_gravity(extrinsic)
        m[0:3,3] = 0
        # let's invert x and y axis to reconvert in actual woord coordinates
        # m[0:3,0:2] *= -1
    
        topic_params[topic] = {
            "extrinsic": extrinsic,
            "extrinsic_inv": extrinsic_inv,
            "K": K,
            "Kinv": Kinv,
            "25d" : False if is25d_single is None else is25d_single,
            "stabilization_matrix" : m
        }

        j = []
        # with open(file, 'r') as fd:
        #     for line in fd:
        #         current_line = json.loads(line)
        #         # go into milliseconds
        #         current_line["timestamp"] /= 1000000
        #         messages.append({
        #             "topic": topic,
        #             "data": current_line
        #         })
        #         j.append(current_line)
        #     # j = json.load(fd)
        with open(file, 'r') as fd:
            data = json.load(fd)
            for current_line in data:
                # go into milliseconds
                # current_line["timestamp"] /= 1000000
                messages.append({
                    "topic": topic,
                    "data": current_line
                })
                j.append(current_line)


    # we have all the messages, sort by timestamp for the subsequent publishing phase
    messages = sorted(messages, key=lambda x: x["data"]["timestamp"])

    start_time = 0
    end_time = 1

    # start_time = 0.5
    # end_time = 0.7

    index_start_time = int(len(messages)*start_time)
    index_end_time = int(len(messages)*end_time)
    if index_end_time == index_start_time:
        if index_end_time < len(messages):
            index_end_time = index_end_time + 1
        else:
            index_start_time = index_start_time + 1

    messages = messages[index_start_time:index_end_time]
    # messages = messages[int(len(messages)*0.9):]
    # messages = messages[120:140:5]

    start_time = messages[0]["data"]["timestamp"]

    print("Sending messages...")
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
            # d = people_to_array(m['topic'], m['data']['people'])
            # print(m['topic'])
            # print(m['data']['continuousState'])
            cstate = m['data']['continuousState']
            if args.patch:
                cstate = [
                    [c[idx] for idx in [0,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]] for c in cstate
                ]
            msg = {
                # 'continuousState': m['data']['continuousState'],
                'continuousState': cstate,
                'frame_id': m['data']['frame_id'],
                'timestamp': m['data']['timestamp'],
                'timestamp_pub': m['data']['timestamp']
            }
            communication.publish_with_topic(m['topic'], msg)
        if args.loop:
            time.sleep(0.5)
        else:
            break
    
if __name__ == '__main__':
    main()
