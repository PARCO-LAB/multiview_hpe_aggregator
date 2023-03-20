#!/usr/bin/env python3

import json
import argparse

HUMAN_PARTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", 
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", 
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", 
    "right_knee", "left_ankle", "right_ankle", "neck"]

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("filename", help="JSON file to read")
    parser.add_argument("filename_out", help="JSON file to write")
    parser.add_argument("--extrinsic",
        help="The extrinsic to publish rototranslation information ",
        required=False)
    args = parser.parse_args()
    parser.parse_args()
    
    import numpy as np
    extrinsic = np.eye(4)
    if(args.extrinsic is not None):
        # extrinsic = np.linalg.inv(np.genfromtxt(args.extrinsic, delimiter=","))
        extrinsic = np.genfromtxt(args.extrinsic, delimiter=",")
        # np.savetxt(sys.argv[1] + '/extrinsics_inverse.txt', np.linalg.inv(np.genfromtxt(sys.argv[1] + "/extrinsics.txt", delimiter=",")), '%.15f')

    with open(args.filename_out, 'w') as out:
        j = []
        with open(args.filename, 'r') as fd:
            for line in fd:
                current_line = json.loads(line)
                new_line = json.loads(line)
                new_line["people"] = []
                for person in current_line["people"]:
                    current_person = {}
                    for h in HUMAN_PARTS:
                        try:
                            joint = person[h]
                            
                            # get the 3D point
                            if len(joint) >= 3:
                                point = joint[0:3]
                                B = np.array([point[0], point[1], point[2], 1])
                                P = np.matmul(extrinsic,B)
                                joint[0] = P[0]
                                joint[1] = P[1]
                                joint[2] = P[2]
                                current_person[h] = joint
                        except Exception as e:
                            joint = []
                    new_line["people"].append(current_person)
                out.write(json.dumps(new_line))
                out.write('\n')
    
if __name__ == "__main__":
    main()
