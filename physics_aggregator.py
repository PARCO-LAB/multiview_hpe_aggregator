import logging
from logging import DEBUG
from communication.simple_json_communication import BasicJsonCommunication
from core import Aggregator
from BiomechanicalModel import DynamicSkeleton, Skeleton


class DynamicAggregator(Aggregator):
    
    def __init__(self, subscriber: BasicJsonCommunication, step=None, window=None, single_person=False, publisher: BasicJsonCommunication | None = None, debug=True, log_lvl=logging.DEBUG):
        super().__init__(subscriber, step, window, single_person, publisher, debug, log_lvl)
        print("eccomi")
    