"""
"""

import os
import json
import argparse
import configparser
import logging
import time

from core import Aggregator
from communication import MqttCommunication, KafkaCommunication
from util import Log

log = Log(__name__, enable_console=True, enable_file=False)

# Script arguments
parser = argparse.ArgumentParser(description="BeFine", epilog="Mirco De Marchi & Michele Boldo")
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
parser.add_argument("--subscriber",
                    "-sub",
                    dest="subscriber",
                    required=False,
                    help="A string between: [\"mqtt\", \"kafka\", \"none\"]",
                    default="none")
parser.add_argument("--publisher",
                    "-pub",
                    dest="publisher",
                    required=False,
                    help="A string between: [\"mqtt\", \"kafka\", \"none\"]",
                    default="none")
parser.add_argument("--single",
                    dest="single",
                    default=False,
                    action="store_true",
                    help="Just a single step of the aggregator (useful for space fusion)")
args = parser.parse_args()


def main():
    # Handle args
    # log_lvl = getattr(logging, args.log_lvl.upper(), logging.DEBUG)
    log_lvl = getattr(logging, args.log_lvl.upper(), logging.ERROR)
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

    topics = json.loads(config["SUBSCRIBE-COMMUNICATION"]["topic"])
    communication_topics = [(t, config["SUBSCRIBE-COMMUNICATION"].getint("qos")) for t in topics]
    
    def get_auth(obj):
        try:
            auth = obj["auth"]
            auth = not ( auth.lower() == 'false' or auth == '0' ) 
        except:
            auth = True
        return auth

    subscriber = subscriber_class(
        communication_topics,
        config["SUBSCRIBE-COMMUNICATION"]["broker-ip"],
        config["SUBSCRIBE-COMMUNICATION"].getint("port"),
        get_auth(config["SUBSCRIBE-COMMUNICATION"]),
        config["SUBSCRIBE-COMMUNICATION"]["clientid"],
        config["SUBSCRIBE-COMMUNICATION"]["username"],
        config["SUBSCRIBE-COMMUNICATION"]["password"],
        None,
        config["GENERAL"].getboolean("debug"), log_lvl
    )

    publisher = None
    if publisher_class is not None:
        publisher = publisher_class(
            None,
            config["PUBLISH-COMMUNICATION"]["broker-ip"],
            config["PUBLISH-COMMUNICATION"].getint("port"),
            get_auth(config["PUBLISH-COMMUNICATION"]),
            config["PUBLISH-COMMUNICATION"]["clientid"],
            config["PUBLISH-COMMUNICATION"]["username"],
            config["PUBLISH-COMMUNICATION"]["password"][1:-1],
            config["PUBLISH-COMMUNICATION"]["topic"] or "/aggregator",
            config["GENERAL"].getboolean("debug"), log_lvl,
            config["PUBLISH-COMMUNICATION"]["protocol"],
            config["PUBLISH-COMMUNICATION"]["sasl_mechanism"]

        )

    # Init aggregator
    aggregator = Aggregator(
        subscriber,
        config["GENERAL"].getint("step-init") if config["GENERAL"]["step-init"] else None,
        config["GENERAL"].getfloat("window") if config["GENERAL"]["window"] else None,
        False,
        publisher,
        config["GENERAL"].getboolean("debug"), log_lvl
    )

    subscriber.set_config_options(
        aggregator, 
        config["SUBSCRIBE-COMMUNICATION"]["options-topic"],
        config["SUBSCRIBE-COMMUNICATION"]["options-path"]
    )

    # Run the system
    subscriber.start()

    if args.single:
        # wait until at least 1 valid message
        while aggregator.subscriber.last_msg_timestamp == -1:
            time.sleep(0.1)
        aggregator.curr_time = aggregator.subscriber.last_msg_timestamp
        aggregator.publish_configuration()
        aggregator.runOnce()
    else:
        aggregator.loop()


if __name__ == '__main__':
    main()