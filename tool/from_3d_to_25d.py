import os
import json
import argparse
import configparser
import logging

import traceback

import sys
# HORRIBLE HACK, but need to get modules to work
sys.path.insert(1, os.path.join(sys.path[0], '..'))
from communication import JsonCommunication, KafkaCommunication, MqttCommunication
from util import Log
from util import GracefulKiller

WEBSOCKET_PORT = 31678
MQTT_SERVER = os.getenv("MQTT_IP", '127.0.0.1')
MQTT_PORT = int(os.getenv("MQTT_PORT", '1883'))
MQTT_USERNAME = os.getenv("MQTT_USERNAME", '')
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", '')
TOPICS = json.loads(os.getenv("MQTT_TOPICS", '["befine/jetsonzed03","befine/jetsonzed04","befine/jetsonzed05","befine/jetsonzed06","befine/jetsonzed07","befine/jetsonzed08","befine/jetsonzed09"]'))

should_convert_to_25d = True

class CycleExitJointPreserve(Exception):
    pass
class CycleExit(Exception):
    pass
import time

def current_milli_time():
    return round(time.time() * 1000)

log = Log(__name__, enable_console=True, enable_file=False)

parser = argparse.ArgumentParser(description="JSON Republisher 2.5D", epilog="Stefano Aldegheri")
parser.add_argument("--log",
                    "-l",
                    dest="log_lvl",
                    required=False,
                    help="log level of the project: DEBUG, INFO, WARNING, ERROR, FATAL",
                    default="ERROR")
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
parser.add_argument("--subscriber",
                    "-sub",
                    dest="subscriber",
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
extrinsic_inv = np.eye(4)
if(args.extrinsic is not None):
    # extrinsic = np.linalg.inv(np.genfromtxt(args.extrinsic, delimiter=","))
    extrinsic = np.genfromtxt(args.extrinsic, delimiter=",")
    extrinsic_inv = np.linalg.inv(extrinsic)
intrinsic = None
Kinv = None
K = None
if(args.intrinsic is not None):
    intrinsic = np.genfromtxt(args.intrinsic, delimiter=",")
    Kinv = np.linalg.inv(intrinsic)
    K = intrinsic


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
    rr = extrinsic.copy()
    rr[0:3,0:3] = rotm
    return rr


import statistics
def person_to_array(person_in, K, Kinv, extrinsics, extrinsics_inv):
    # Go with format "continuousState"

    HUMAN_PARTS = ["nose", "left_ear", "right_ear", 
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", 
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
    "right_knee", "left_ankle", "right_ankle", "neck"]

    # translate in camera space
    person_camera_space = json.loads(json.dumps(person_in))
    for h in range(len(person_camera_space)):
        try:
            joint = person_camera_space[h]
            person_camera_space[h][0:3] = np.matmul(extrinsics_inv,np.hstack([joint[0:3], 1]))[0:3]
        except:
            pass
    
    m = get_rt_gravity(extrinsics)
    m[0:3,3] = 0
    person_out = []

    person = person_camera_space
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
            p = d[KEYS[key]][0:3]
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
        try:
            pivot_point = [ statistics.median([h[i] for h in person if h[i] is not None]) for i in range(3)]
        except Exception as e:
            log.e("Person skeleton full of None, no a single point valid!")
            log.e(person)
    if pivot_point is not None:
        pivot_point = np.array(pivot_point)

    person = person_in
    for h in range(len(person)):
        try:
            joint = person[h]
            point = joint[0:3]
            if(any([p is None for p in point]) or len(point) < 3):
                raise CycleExit("Just to exit cycle")
            # The starting point in camera space
            # P = np.array([point[0], point[1], point[2], 1])
            P = np.matmul(extrinsics_inv,np.hstack([joint[0:3], 1]))[0:3]
            
            # The code below should be made using simpler geometric transformations,
            # since it is "simply" a depth lookup due the camera orientation with varying application distance.
            # However, since I cannot visualize clearly how to do it, this is another way to do the
            # same thing. Basically, it flatten the skeleton in the camera space, it applies a rotation to 
            # find the correct plane, and the it uses that depth to perform another deprojection.
            # A working hack due to timeline

            # project everything in fixed distance from camera
            
            # get the 2D keypoints
            p2da = np.matmul(K,P[0:3])
            p2da = p2da / p2da[2]
            pp = p2da
            depth_to_mult = pivot_point[2]
            P = np.matmul(Kinv, pp) * depth_to_mult
            P = np.hstack([P, 1])

            # now, the point is in plane with the camera.
            # Tilt skeleton so we match the camera orientation: we will have
            # the skeleton *ROTATED* in the right plane

            # Rotate in function of the pivot
            Tforward = np.eye(4)
            Tforward[0:3, 3] = -pivot_point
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
            
            # transform the point in the world space
            P = np.matmul(extrinsic,P)
            
            joint[0] = P[0]
            joint[1] = P[1]
            joint[2] = P[2]

        except CycleExit as e:
            joint = []
        except CycleExitJointPreserve as e:
            pass
        except Exception as e:
            print(e)
            # traceback.print_exc()
            # traceback.print_exception(*sys.exc_info())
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

def people_to_array(m, K, Kinv, extrinsic, extrinsic_inv):
    people = []
    for person in m:
        people.append(person_to_array(person, K, Kinv, extrinsic, extrinsic_inv))
    return people

subscriber = None
publisher = None

def process_message(msg):
    global should_convert_to_25d
    if should_convert_to_25d:
        global subscriber, publisher
        global K, Kinv, extrinsic, extrinsic_inv
        a = people_to_array(msg["continuousState"], K, Kinv, extrinsic, extrinsic_inv)
        msg["continuousState"] = a
    publisher.publish(msg)

    return msg

def onmessage_ws(mqttc, obj, msg):
    global subscriber, publisher
    m_decode = str(msg.payload)
    m_decode = m_decode[2: len(m_decode) - 1]
    m_in = json.loads(m_decode)

    m_in = process_message(m_in)

def main():
    global subscriber, publisher, should_convert_to_25d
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
    subscriber_class, publisher_class = None, None
    if args.publisher == "kafka":
        publisher_class = KafkaCommunication
    elif args.publisher == "mqtt":
        publisher_class = MqttCommunication
    
    if args.subscriber == "kafka":
        subscriber_class = KafkaCommunication
    elif args.subscriber == "mqtt":
        subscriber_class = MqttCommunication
    
    def get_auth(obj):
        try:
            auth = obj["auth"]
            auth = not ( auth.lower() == 'false' or auth == '0' ) 
        except:
            auth = True
        return auth
    if subscriber_class is not None:
        subscriber = subscriber_class(
            (config["SUBSCRIBE-COMMUNICATION"]["topic"], config["SUBSCRIBE-COMMUNICATION"].getint("qos")),
            config["SUBSCRIBE-COMMUNICATION"]["broker-ip"],
            config["SUBSCRIBE-COMMUNICATION"].getint("port"),
            get_auth(config["SUBSCRIBE-COMMUNICATION"]),
            config["SUBSCRIBE-COMMUNICATION"]["clientid"],
            config["SUBSCRIBE-COMMUNICATION"]["username"],
            config["SUBSCRIBE-COMMUNICATION"]["password"],
            config["PUBLISH-COMMUNICATION"]["topic"] or "/aggregator",
            config["GENERAL"].getboolean("debug"),
            log_lvl=log_lvl
        )
        subscriber.fn_onmessage = onmessage_ws
    if publisher_class is not None:
        publisher = publisher_class(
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
    try:
        print("Should convert?")
        should_convert_to_25d = config["GENERAL"].getboolean("convert")
        print("YES" if should_convert_to_25d else "NO!")
    except Exception as e:
        print("NO")
        pass

    # process_message(json.loads('{"continuousState": [[[7.550601959228516, -2.8406295776367188, 1.3923709392547607], [7.4329752922058105, -2.8201491832733154, 1.4814916849136353], [], [7.342354774475098, -2.878115177154541, 1.2978227138519287], [7.600615501403809, -2.9199676513671875, 1.2526798248291016], [7.2714996337890625, -2.773026943206787, 0.997913122177124], [7.766691207885742, -3.029749631881714, 0.9031727313995361], [7.386906147003174, -2.627467155456543, 0.7996881008148193], [7.813477993011475, -2.75138783454895, 0.9551849365234375], [7.342026710510254, -2.614537477493286, 0.9233615398406982], [7.5218610763549805, -2.7448434829711914, 0.8326101303100586], [7.447851181030273, -2.323761224746704, 0.8185222148895264], [7.4135823249816895, -1.6502437591552734, 1.5129672288894653], [7.334170818328857, -1.548597812652588, 1.0518367290496826], [7.388706207275391, -1.5435705184936523, 1.1144297122955322], [7.462903022766113, -2.860830068588257, 1.2960259914398193], [7.471485137939453, -2.8990414142608643, 1.2752512693405151], [7.431943893432617, -2.679690361022949, 0.8779858350753784]]], "frame_id": 18446744073709551615, "timestamp": 1679507270708, "timestamp_pub": 1679507270830}'))
    # with open('../error_jetsonzed09/state.txt') as f:
    #     process_message(json.load(f))
    # human = {
    #     "continuousState": [[
    #         [ 0, 0, 1.70],
    #         [-0.1, 0, 1.75],
    #         [ 0.1, 0, 1.75],
    #         [-0.25, 0, 1.50],
    #         [ 0.25, 0, 1.50],
    #         [-0.4, 0, 1.25],
    #         [ 0.26, -0.2, 1.90],
    #         [-0.4, 0, 0.90],
    #         [ 0.26, 0, 2.15],
    #         [-0.25, 0, 1.00],
    #         [ 0.25, 0, 1.00],
    #         [-0.25, 0, 0.7],
    #         [ 0.25, 0, 0.7],
    #         [-0.25, 0, 0.2],
    #         [ 0.25, 0, 0.2],
    #         [ 0, 0, 1.55],
    #         [ 0, 0, 1.45],
    #         [ 0, 0, 1.05]
    #     ]],
    #     "frame_id": 18446744073709551615,
    #     "timestamp": 1679507270708,
    #     "timestamp_pub": 1679507270830
    # }
    # human["continuousState"][0] = [[human["continuousState"][0][i][j]-[-6.62562888, 2.16364017, 0][j] for j in range(3)] for i in range(18)]
    # publisher.publish_with_topic("vicon", human)
    # process_message(human)

    subscriber.start()
    killer = GracefulKiller()
    while not killer.kill_now:
        time.sleep(0.001)
    
if __name__ == '__main__':
    main()
