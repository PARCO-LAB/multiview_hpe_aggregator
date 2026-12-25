"""
"""

import os

# One thread for the maths libraries, set before numpy loads them: the matrices here are small, and OpenBLAS spends more
# time handing them out to its threads than computing (COMETH: 79 -> 28 ms per step). An exported value wins.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import argparse
import configparser
import logging
import time
from typing import Literal

from core import Aggregator
from communication import MqttCommunication, KafkaCommunication
from physics_aggregator import DynamicAggregator
from ray_aggregator import RayAggregator
from util import Log, GlobalOption

log = Log(__name__, enable_console=True, enable_file=False)

from tap import Tap
class ArgumentParser(Tap):
    log: Literal["DEBUG", "INFO", "WARNING", "ERROR", "FATAL"] = "INFO"
    """Log level of the project"""
    config : str = "defconfig.ini"
    """path to configuration file with all settings"""
    subscriber  : Literal["mqtt", "kafka", "none"] = "none"
    """source to connect to"""
    publisher  : Literal["mqtt", "kafka", "none"] = "none"
    """publisher to publish to"""
    single: bool = False
    """Just a single step of the aggregator (useful for space fusion)"""
    aggregator: Literal["standard", "cometh", "cometh-rgb"] = "cometh"
    """kind of aggregator (cometh-rgb: 2D poses of calibrated RGB cameras)."""
    enable_filter: bool = False
    """enable FLK filtering at the end of the pipeline"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, underscores_to_dashes=True, **kwargs)
    
# Script arguments
parser = ArgumentParser(description="BeFine", epilog="Mirco De Marchi; Michele Boldo; Stefano Aldegheri; Enrico Martini")
args = parser.parse_args()


def main():
    # Handle args
    # log_lvl = getattr(logging, args.log_lvl.upper(), logging.DEBUG)
    log_lvl = getattr(logging, args.log.upper(), logging.ERROR)
    log.set_level(log_lvl)
    config_file = os.path.join(os.path.dirname(__file__), args.config)
    if not os.path.exists(config_file):
        log.f("Configuration file do not find, exit")
        return

    # Handle config
    config = configparser.ConfigParser(allow_no_value=True)
    config.read(config_file)
    GlobalOption.HEIGHT_AXIS = config["GENERAL"].getint("height-axis", fallback=2)
    GlobalOption.ARROW_UP = config["GENERAL"].getint("arrow-up", fallback=1)
    GlobalOption.COMETH_PRIOR = config["GENERAL"].get("cometh-prior", fallback="")
    GlobalOption.COMETH_RAY_SINGLE = config["GENERAL"].getboolean("cometh-single", fallback=GlobalOption.COMETH_RAY_SINGLE)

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

    subscriber_options = {}
    if subscriber_class is MqttCommunication:
        subscriber_options["topic_suffix"] = config["SUBSCRIBE-COMMUNICATION"].get("topic-suffix", fallback="")

    subscriber = subscriber_class(
        communication_topics,
        config["SUBSCRIBE-COMMUNICATION"]["broker-ip"],
        config["SUBSCRIBE-COMMUNICATION"].getint("port"),
        get_auth(config["SUBSCRIBE-COMMUNICATION"]),
        config["SUBSCRIBE-COMMUNICATION"]["clientid"],
        config["SUBSCRIBE-COMMUNICATION"]["username"],
        config["SUBSCRIBE-COMMUNICATION"]["password"],
        None,
        config["GENERAL"].getboolean("debug"),
        log_lvl,
        **subscriber_options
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
            config["GENERAL"].getboolean("debug"),
            log_lvl,
            config["PUBLISH-COMMUNICATION"]["protocol"],
            config["PUBLISH-COMMUNICATION"]["sasl_mechanism"]
        )

    # Init aggregator
    if args.aggregator.lower() in ("cometh", "cometh-rgb"):
        aggregator = (DynamicAggregator if args.aggregator.lower() == "cometh" else RayAggregator)(
            subscriber,
            config["GENERAL"].getfloat("step-init") if config["GENERAL"]["step-init"] else None,
            config["GENERAL"].getfloat("window") if config["GENERAL"]["window"] else None,
            False,
            publisher,
            config["GENERAL"].getboolean("debug"),
            log_lvl,
            args.enable_filter
        )
    elif args.aggregator.lower() == "standard":
        aggregator = Aggregator(
            subscriber,
            config["GENERAL"].getint("step-init") if config["GENERAL"]["step-init"] else None,
            config["GENERAL"].getfloat("window") if config["GENERAL"]["window"] else None,
            False,
            publisher,
            config["GENERAL"].getboolean("debug"),
            log_lvl,
            args.enable_filter
        )
    else:
        raise NotImplementedError("not recognized backbone")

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
