"""Provide the path functionality"""
import os

RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), "..", "results")

KEY_SKELETON = "continuousState"
KEY_MESSAGE = "timestamp"
KEY_PUBLISH = "timestamp_pub"
KEY_FRAME_ID = "frame_id"

# these values (for now hardcoded) describe volume in which camera operates.
# format: [xc yc zc xs ys zs], where *c is center, *s is scale
# so, a row [1 2 3 4 5 6] is a box of x length = 4, y length = 5, z length = 6
# centered at point (1,2,3) (in x,y,z)
VALID_BOXES = {
    "befine/jetsonzed03": [17.020144799137,-4.52009758735773,2,12.5,4.5,4.5],
    "befine/jetsonzed04": [17.157,-1.42673322468492,2,12.5,3.5,4.5],
    "befine/jetsonzed05": [6.749,-0.8,2,4.9,12.8,4.5],
    "befine/jetsonzed06": [3.90899999999999,-1.835,2,4.7,3.5,4.5],
    "befine/jetsonzed07": [1.438,-3.544,2,5.99999999999999,5.19999999999999,4.5],
    "befine/jetsonzed08": [4.488,-3.4138539119511,2,3.1,2.9,4.5],
    "befine/jetsonzed09": [7.69189392991713,-4.38010161040754,2,4.3,4.1,4.5]
}


from dataclasses import dataclass

@dataclass
class Option:
    max_distance_from_center: float

global_options = Option(
    2
)