# This script takes 2 json as input and merges them into a single one
import json
import sys

J1 = {}
J2 = {}

def merge_json(json1, json2, json3, hz = 30):
    # Open the files
    with open(json1) as f:
        data1 = json.load(f)
    with open(json2) as f:
        data2 = json.load(f)



    # --------------------------------------------------------------------------
    # SINCRONIZZAZIONE BASATA SU FRAME ID
    # for frame in data1:
    #     J1[frame["frame_id"]] = frame
    # for frame in data2:
    #     J2[frame["frame_id"]] = frame

    # ids = sorted(list(J1.keys())) # tutti i frames di J1
    # for frame_j2 in list(J2.keys()):
    #     if frame_j2 not in ids:
    #         ids.append(frame_j2)
    
    
    # --------------------------------------------------------------------------
    # SINCRONIZZAZIONE BASATA SU TIMESTAMP VECCHIA
    # for frame in data1:
    #     J1[frame["timestamp"]] = frame
    # for frame in data2:
    #     J2[frame["timestamp"]] = frame

    # ids = sorted(list(J1.keys())) # tutti i frames di J1
    # for frame_j2 in list(J2.keys()):
    #     if frame_j2 not in ids:
    #         ids.append(frame_j2)
    
    
    
    # --------------------------------------------------------------------------
    # SINCRONIZZAZIONE BASATA SU TIMESTAMP NUOVA

    for frame in data1:
        J1[frame["timestamp"]] = frame
    for frame in data2:
        J2[frame["timestamp"]] = frame

    
    ids = sorted(list(J1.keys())) # tutti i timestamps di J1
    
    for frame_j2 in list(J2.keys()):
        if frame_j2 not in ids:
            # Cerco se questo frame magari è vicino ad un frame di J1 
            mask = [abs(frame_j2 - frame_j1)/1000000000 <= 0.5/hz for frame_j1 in ids]
            candidates = [ids[i] for i in range(len(ids)) if mask[i]]
            # Se J2 ha un timestamp che J1 ha, ma è abbastanza vicino, lo aggrego
            if candidates:
                print(len(candidates))
                min_id = min(candidates)
                J2[min_id] = J2[frame_j2]
            # Se J2 ha un timestamp che J1 non ha, lo aggiungo a J1
            else:
                ids.append(frame_j2)

    
    data3 = []
    
    c1 = 0
    c2 = 0
    c3 = 0

    for frame_id in sorted(ids):
        # è solo su j1
        if frame_id in J1.keys() and not frame_id in J2.keys():
            data3.append(J1[frame_id])
            c1 += 1
        # è solo su j2
        elif frame_id in J2.keys() and not frame_id in J1.keys():
            data3.append(J2[frame_id])
            c2 += 1
        # è su entrambi
        else:
            c3 += 1
        # elif frame_id in J2.keys() and frame_id in J1.keys():
            frame_merged = {}
            frame_merged["timestamp"] = J1[frame_id]["timestamp"]
            
            frame_merged["scene"] = J1[frame_id]["scene"]
            
            for s in J2[frame_id]["scene"]:
                s["body_id"] += 50
                frame_merged["scene"].append(s)
            data3.append(frame_merged)  


    print("only J1: ", c1)
    print("only J2: ", c2)
    print("both   : ", c3)

    # # Write the merged files
    with open(json3, 'w') as f:
        json.dump(data3, f)



if __name__ == "__main__":
    merge_json(sys.argv[1],
               sys.argv[2],
               sys.argv[3])

# if __name__ == "__main__":
#     merge_json("/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_tools1.gt.viewer.json",
#                "/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_tools1.cometh.6.7.viewer.json",
#                "/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_tools1.cometh.6.7_vs_gt.viewer.json")

# if __name__ == "__main__":
#     merge_json("/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_sports1.gt.viewer.json",
#                "/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_sports1.cometh.6.7.viewer.json",
#                "/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_sports1.cometh.6.7_vs_gt.viewer.json")

    
    