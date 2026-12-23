import os
import json
import argparse
import configparser
import logging
from typing import List, Literal, Optional

from communication.mqtt_communication import MqttCommunication
from core import Aggregator
from physics_aggregator import DynamicAggregator
# from communication import JsonCommunication, KafkaCommunication, MqttCommunication, BasicJsonCommunication
from communication import BasicJsonCommunication
from util import Log, GlobalOption

from tap import Tap
class ArgumentParser(Tap):
    sources : List[str]
    """List of sources file to load the information from"""
    topics  : List[str]
    """Topic to load the info used for camera distance computation """
    log: Literal["DEBUG", "INFO", "WARNING", "ERROR", "FATAL"] = "FATAL"
    """Log level to report"""
    config: str = "defconfig.ini"
    """path to configuration file with all settings"""
    output: str = "aggregator.json"
    """Output path for aggregator data"""
    enable_filter: bool = False
    """Enable FLK filtering"""
    height_axis: int = 1
    """Height axis for offline Panoptic data (Y by default)."""
    arrow_up: int = -1
    """Direction of the vertical axis for offline Panoptic data."""

parser = ArgumentParser()
args = parser.parse_args()

log = Log(__name__, enable_console=True, enable_file=False)

class Publisher:
    def publish(any):
        print(any)
        pass
class FakePublisher:
    publisher: Publisher
    def __init__(self) -> None:
        self.publisher = Publisher()
    def set_config_options(*any):
        pass
    def publish_info(any):
        pass
    def publish(any, any2):
        pass


def main():
    GlobalOption.HEIGHT_AXIS = args.height_axis
    GlobalOption.ARROW_UP = args.arrow_up
    # Handle args
    log_lvl = getattr(logging, args.log, logging.DEBUG)
    log.set_level(log_lvl)
    config_file = os.path.join(os.path.dirname(__file__), args.config)
    if not os.path.exists(config_file):
        log.f("Configuration file do not find, exit")
        return

    # Handle config
    config = configparser.ConfigParser(allow_no_value=True)
    config.read(config_file)

    # Init communication
    if args.topics is not None:
        topics = args.topics
    else:
        topics = json.loads(config["SUBSCRIBE-COMMUNICATION"]["topic"])
    
    communication_topics = [(t, config["SUBSCRIBE-COMMUNICATION"].getint("qos")) for t in topics]
    print(communication_topics)
    json_communication = BasicJsonCommunication(
        communication_topics,
        args.sources,
        config["GENERAL"].getboolean("debug")
    )

    communication = None
    communication_class = None
    communication_class = BasicJsonCommunication


    if communication_class is not None:
        communication = FakePublisher()
        # communication = MqttCommunication(
        #     None,
        #     config["PUBLISH-COMMUNICATION"]["broker-ip"],
        #     config["PUBLISH-COMMUNICATION"].getint("port"),
        #     False,
        #     config["PUBLISH-COMMUNICATION"]["clientid"],
        #     config["PUBLISH-COMMUNICATION"]["username"],
        #     config["PUBLISH-COMMUNICATION"]["password"][1:-1],
        #     config["PUBLISH-COMMUNICATION"]["topic"] or "/aggregator",
        #     config["GENERAL"].getboolean("debug"),
        #     log_lvl,
        #     config["PUBLISH-COMMUNICATION"]["protocol"],
        #     config["PUBLISH-COMMUNICATION"]["sasl_mechanism"]
        # )

    # Init aggregator
    log.i("Aggregator type: {}".format("single person" if False else "multi person"))
    aggregator = DynamicAggregator(
        json_communication,
        config["GENERAL"].getfloat("step-init") if config["GENERAL"]["step-init"] else None,
        config["GENERAL"].getfloat("window") if config["GENERAL"]["window"] else None,
        False,
        communication,
        config["GENERAL"].getboolean("debug"),
        logging.getLevelName(args.log),
        args.enable_filter
    )

    # communication.set_config_options(aggregator, config["SUBSCRIBE-COMMUNICATION"]["options-topic"], config["SUBSCRIBE-COMMUNICATION"]["options-path"])

    # Run the system
    aggregator.loopCustom(args.output)

if __name__ == '__main__':
    main()
