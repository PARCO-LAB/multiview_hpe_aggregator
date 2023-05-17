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
import statistics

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

def from_3d_to_25d(joint_camera_space, pivot_point_camera_space, extrinsic, K, Kinv, stabilization_matrix):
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
            p = d[KEYS[key]]
            if any([j is None  for j in p]):
                p = None
            else:
                p[:3]
            return p
        except KeyError as e:
            return None
    pivot_point = None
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

def person_to_array(person_in, extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix):
    # Go with format "continuousState"
    # could be, for some bug, an empty person. skip this part if we see it!
    if(len(person_in) == 0):
        return None

    HUMAN_PARTS = ["nose", "left_ear", "right_ear", 
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", 
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
    "right_knee", "left_ankle", "right_ankle", "neck"]

    person_in = person_in[:len(HUMAN_PARTS)]

    # translate in camera space
    person_camera_space = json.loads(json.dumps(person_in))
    for h,name in enumerate(HUMAN_PARTS):
        try:
            joint = person_camera_space[h]
            if(len(joint) > 0 and all([j is not None for j in joint])):
                person_camera_space[h] = (np.matmul(extrinsic_inv,np.hstack([joint[0:3], 1])))[0:3].tolist()
            else:
                person_camera_space[h] = [None, None, None]
        except TypeError as e:
            raise(e)
        except KeyError as e:
            pass

    pivot_point_camera_space = get_pivot(person_camera_space)
    if pivot_point_camera_space is None:
        return []
    pivot_point_camera_space = np.array(pivot_point_camera_space)
    
    person_out = []
    
    for h,name in enumerate(HUMAN_PARTS):
        try:
            joint = person_in[h]
            joint_camera_space = person_camera_space[h]

            try:
                if all([p is not None for p in joint_camera_space]):
                    new_joint = from_3d_to_25d(joint_camera_space, pivot_point_camera_space,
                                                extrinsic, K, Kinv, stabilization_matrix).tolist()
                    joint = new_joint
            except Exception as e:
                print(person_in)
                print(person_camera_space)
                print(pivot_point_camera_space)
                print(joint_camera_space)
                raise(e)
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
    if(len(person_out) < 18):
        # add the point of mid shoulder and mid hip only if not already present in the original one!
        # mid shoulder
        person_out.append([avg(person_out[3][k], person_out[4][k]) for k in range(3)])
        # mid hip
        person_out.append([avg(person_out[9][k], person_out[10][k]) for k in range(3)])
    
    return person_out

def people_to_array(people_in, extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix):
    people = []
    for person in people_in:
        new_p = person_to_array(person, extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix)
        if new_p is not None:
            people.append(new_p)
    return people

subscriber = None
publisher = None

def process_message(msg):
    global should_convert_to_25d
    if should_convert_to_25d:
        global subscriber, publisher
        global K, Kinv, extrinsic, extrinsic_inv, stabilization_matrix
        d = msg["continuousState"]
        a = people_to_array(d, extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix)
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
    if args.subscriber not in ["kafka", "mqtt", "none"]:
        log.e("subscriber argument is not in [\"mqtt\", \"kafka\", \"none\"]")
        return
    if args.publisher not in ["kafka", "mqtt", "none"]:
        log.e("publisher argument is not in [\"mqtt\", \"kafka\", \"none\"]")
        return 
    subscriber_class, publisher_class = None, None

    try:
        s_class = config["SUBSCRIBE-COMMUNICATION"]["communicator"]
        if s_class == "kafka":
            subscriber_class = KafkaCommunication
        elif s_class == "mqtt":
            subscriber_class = MqttCommunication
    except:
        pass
    try:
        p_class = config["PUBLISH-COMMUNICATION"]["communicator"]
        if p_class == "kafka":
            publisher_class = KafkaCommunication
        elif p_class == "mqtt":
            publisher_class = MqttCommunication
    except:
        pass

    if args.subscriber == "kafka":
        subscriber_class = KafkaCommunication
    elif args.subscriber == "mqtt": # mqtt
        subscriber_class = MqttCommunication

    if args.publisher == "kafka":
        publisher_class = KafkaCommunication
    elif args.publisher == "mqtt": 
        publisher_class = MqttCommunication
    
    def get_auth(obj):
        try:
            auth = obj["auth"]
            auth = not ( auth.lower() == 'false' or auth == '0' ) 
        except:
            auth = True
        return auth
    
    if subscriber_class is not None:
        subscriber = subscriber_class(
            [(config["SUBSCRIBE-COMMUNICATION"]["topic"], config["SUBSCRIBE-COMMUNICATION"].getint("qos"))],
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

    global extrinsic, extrinsic_inv, K, Kinv, stabilization_matrix
    extrinsic = np.eye(4)
    extrinsic_inv = np.eye(4)
    if(args.extrinsic is not None):
        extrinsic = np.genfromtxt(args.extrinsic, delimiter=",")
        extrinsic_inv = np.linalg.inv(extrinsic)
    stabilization_matrix = get_rt_gravity(extrinsic)
    stabilization_matrix[0:3,3] = 0

    Kinv = None
    K = None
    if(args.intrinsic is not None):
        K = np.genfromtxt(args.intrinsic, delimiter=",")
        Kinv = np.linalg.inv(K)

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
