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
parser.add_argument("--store",
                    dest="store",
                    default=False,
                    action="store_true",
                    help="Retain the messages")
parser.add_argument("--clear",
                    dest="clear",
                    default=False,
                    action="store_true",
                    help="Clear the messages")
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
parser.add_argument("--extrinsic",
        help="The extrinsic to publish rototranslation information ",
        required=False)
parser.add_argument("--intrinsic",
        help="The intrinsic to publish 2.5D information ",
        required=False)
parser.add_argument("t",
        help="The timestamp approssimate to publish, in ms since start of common time ",
        type=int)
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

    for h in HUMAN_PARTS:
        try:
            joint = person[h]
            
            point = joint[0:3]
        except KeyError as e:
            # human part not present: empty joint!
            joint = []
        except Exception as e:
            raise(e)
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

    t = args.t

    # loop for the publishing
    min_ts = dict()
    for topic, file in zip(args.topics, args.sources):
        with open(file, 'r') as fd:
            j = []
            for line in fd:
                replace = False
                current_line = json.loads(line)
                if topic not in min_ts:
                    replace = True
                else:
                    replace = current_line["timestamp"] < min_ts[topic]

                if replace:
                    min_ts[topic] = current_line["timestamp"]

    messages_to_publish = dict()
    min_ts = max(min_ts.values())
    for topic, file in zip(args.topics, args.sources):
        with open(file, 'r') as fd:
            j = []
            for line in fd:
                current_line = json.loads(line)
                replace = False


                # go into milliseconds
                if topic not in messages_to_publish:
                    replace = True
                else:
                    m = 1000000
                    replace = abs(t*m+min_ts-current_line["timestamp"]) < abs(t*m+min_ts-messages_to_publish[topic][0])

                if replace:
                    ts = current_line["timestamp"]
                    current_line["timestamp"] /= 1000000

                    # avoid using 2d and other stuff, just plain 3d
                    current_line["people"] = [ {joint: person[joint][:3] for joint in person} for person in current_line["people"]]
                    messages_to_publish[topic] = (ts, topic, current_line)

    messages = []
    for ts, topic, msg in messages_to_publish.values():
        messages.append({
            "topic": topic,
            "data": msg
        })

    # we have all the messages, sort by timestamp for the subsequent publishing phase
    messages = sorted(messages, key=lambda x: x["data"]["timestamp"])

    start_time = 0
    end_time = 1
    # start_time = 0.1
    # end_time = 0.13
    messages = messages[int(len(messages)*start_time):int(len(messages)*end_time)]
    # messages = messages[int(len(messages)*0.9):]
    # messages = messages[120:140:5]

    start_time = messages[0]["data"]["timestamp"]

    print("Sending messages...")
    while True:
        simulation_time_multiplier = args.multiplier
        start_time_simulation = current_milli_time()

        for m in messages:
            # wait until enough time has passed consider time dilation
            m = json.loads(json.dumps(m))
            delta_to_reach = m["data"]["timestamp"] - start_time
            while (current_milli_time() - start_time_simulation)*simulation_time_multiplier < delta_to_reach:
                # not enough time is passed!
                time.sleep(0.001)
            # now we can safely publish
            d = people_to_array(m['data']['people'], extrinsic)
            msg = {
                'continuousState': d,
                'frame_id': m['data']['i'],
                'timestamp': m['data']['timestamp'],
                'timestamp_pub': m['data']['timestamp']
            }

            if args.clear:
                print('clearing')
                communication.publish_with_topic(m['topic'], None, retain=False)
            communication.publish_with_topic(m['topic'], msg, retain=args.store)
        if args.loop:
            time.sleep(1)
        else:
            break
    
if __name__ == '__main__':
    main()
