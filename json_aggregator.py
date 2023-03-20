import os
import json
import argparse
import configparser
import logging




from core import Aggregator
from communication import JsonCommunication, KafkaCommunication, MqttCommunication
from util import Log

log = Log(__name__, enable_console=True, enable_file=False)


parser = argparse.ArgumentParser(description="JSON Aggregator", epilog="Mirco De Marchi & Michele Boldo")
parser.add_argument("--sources",
                    "-s",
                    dest="sources",
                    required=True,
                    nargs='+',
                    help="path to the camera sources json")
parser.add_argument("--singlep",
                    dest="singlep",
                    action="store_true",
                    help="Device name")
parser.add_argument("--log",
                    "-l",
                    dest="log_lvl",
                    required=False,
                    help="log level of the project: DEBUG, INFO, WARNING, ERROR, FATAL",
                    default="DEBUG")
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
    topics = json.loads(config["SUBSCRIBE-COMMUNICATION"]["topic"])
    communication_topics = [(t, config["SUBSCRIBE-COMMUNICATION"].getint("qos")) for t in topics]
    json_communication = JsonCommunication(
        communication_topics,
        args.sources,
        config["GENERAL"].getboolean("debug")
    )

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
            config["GENERAL"].getboolean("debug")
        )

    # Init aggregator
    log.i("Aggregator type: {}".format("single person" if args.singlep else "multi person"))
    aggregator = Aggregator(
        json_communication,
        config["GENERAL"].getfloat("step-init") if config["GENERAL"]["step-init"] else None,
        config["GENERAL"].getfloat("window") if config["GENERAL"]["window"] else None,
        args.singlep,
        communication,
        config["GENERAL"].getboolean("debug")
    )

    communication.set_config_options(aggregator, config["SUBSCRIBE-COMMUNICATION"]["options-topic"], config["SUBSCRIBE-COMMUNICATION"]["options-path"])

    # Run the system
    json_communication.start()
    aggregator.loop(False)

if __name__ == '__main__':
    main()
