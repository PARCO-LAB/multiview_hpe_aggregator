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

data = {
    "continuousState": [
        [
            [
                6.779597282409668,
                -1.803279161453247,
                2.3911821842193604
            ],
            [
                6.699193000793457,
                -2.0291688442230225,
                2.311707019805908
            ],
            [
                6.895035743713379,
                -1.8417816162109375,
                2.3979923725128174
            ],
            [
                6.6456685066223145,
                -1.795482873916626,
                2.2026877403259277
            ],
            [
                6.997554779052734,
                -1.8197910785675049,
                2.1998403072357178
            ],
            [
                6.48585319519043,
                -1.804762363433838,
                1.9369832277297974
            ],
            [
                7.1684794425964355,
                -1.84421968460083,
                1.9101033210754395
            ],
            [
                6.341665744781494,
                -1.7322578430175781,
                1.7028580904006958
            ],
            [
                7.318066120147705,
                -1.783060073852539,
                1.6752561330795288
            ],
            [
                6.692953109741211,
                -1.4607429504394531,
                1.794480562210083
            ],
            [
                6.939655780792236,
                -1.4914960861206055,
                1.770621657371521
            ],
            [
                6.681332111358643,
                -1.2831051349639893,
                1.4341238737106323
            ],
            [
                6.937665939331055,
                -1.2908673286437988,
                1.4374388456344604
            ],
            [],
            [],
            [
                6.8202314376831055,
                -1.77628493309021,
                2.216536521911621
            ],
            [
                6.821611404418945,
                -1.8076369762420654,
                2.201263904571533
            ],
            [
                6.8163042068481445,
                -1.4761195182800293,
                1.7825510501861572
            ]
        ]
    ],
    "frame_id": 18446744073709551615,
    "timestamp": 1717169239428,
    "timestamp_pub": 1717169239659
}

parser = argparse.ArgumentParser(description="JSON Republisher", epilog="Stefano Aldegheri")
parser.add_argument("--sources",
                    "-s",
                    dest="sources",
                    required=False,
                    nargs='+',
                    help="path to the camera sources json")
parser.add_argument("--topics",
                    "-t",
                    dest="topics",
                    required=False,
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

    print("Sending messages...")
    while True:
        msg = data
        communication.publish_with_topic('befine/jetsonzed05', msg)
        time.sleep(0.067)
    
if __name__ == '__main__':
    main()
