"""

"""

import numpy as np
from scipy.spatial import distance_matrix
from scipy.optimize import linear_sum_assignment

from skeleton import Skeleton

MAX_QUEUE_SIZE = 15
COUNT_INVALID = 6

class TemporalFusion:

    def __init__(self):
        self.history = None
        self.queue_size = 0
        self.used_ids = []

    def get_available_id(self):
        i = 0
        while True:
            if i not in self.used_ids:
                return i
            i += 1

    def run(self, skeletons, mode="linear_sum_assign"):
        skeletons = Skeleton.remove_empty(skeletons)
        if np.isnan(skeletons).all() or len(skeletons) == 0:
            return self
        if self.history is None:
            self.history = {"h" + str(i): [e] for i, e in enumerate(skeletons)}
            self.used_ids = [i for i in range(len(skeletons))]
            self.queue_size = 1
            return self
        if mode == "linear_sum_assign":
            map_mask = []

            #new_key = "h" + str(int(list(self.history.keys())[-1][1:]) + 1)
            new_key = None
            for t in range(self.queue_size):
                history_i = {body_id: self.history[body_id][t] for body_id in self.history 
                                if len(self.history[body_id]) > t and self.history[body_id][t] is not None}
                history = np.array(list(history_i.values()))
                idx_to_name = dict(zip(range(history.shape[0]), history_i.keys()))
                history_centers = Skeleton.center(history) #?
            
                skeleton_centers = Skeleton.center(skeletons)
                cost_matrix = distance_matrix(skeleton_centers, history_centers)
                row_ind, col_ind = linear_sum_assignment(cost_matrix)

                # Manage update
                current_map = {}
                for i in range(row_ind.shape[0]):
                    current_map[row_ind[i]] = idx_to_name[col_ind[i]]

                # Manage addition
                idxs_to_add = set(range(skeletons.shape[0])).difference(set(row_ind))
                if new_key is None or len(new_key) == 0 :
                    new_key = []
                    for i in idxs_to_add:
                        new_key.append("h" + str(self.get_available_id()))
                for i in range(len(idxs_to_add)):
                    current_map[list(idxs_to_add)[i]] = new_key[i]

                map_mask.append(current_map)


            curr_body_ids = list(self.history.keys()) + (new_key if new_key else [])
            body_ids_for_skeleton_idx = [[m[s_idx] for m in map_mask if s_idx in m] for s_idx in range(len(skeletons))]
            body_ids_skeleton_idx_cost_matrix = [[-body_ids_of_skeleton.count(body_id) for body_id in curr_body_ids] for body_ids_of_skeleton in body_ids_for_skeleton_idx]
            row_ind, col_ind = linear_sum_assignment(body_ids_skeleton_idx_cost_matrix)
            # body_id_for_skeleton = [max(l, key=l.count) for l in body_ids_for_skeleton_idx]
            body_id_for_skeleton = [""] * row_ind.shape[0]
            
            for i in range(row_ind.shape[0]):
                body_id_for_skeleton[i] = curr_body_ids[col_ind[i]]
            curr_body_ids = body_id_for_skeleton

            # Manage update
            for i in range(len(skeletons)):
                if body_id_for_skeleton[i] not in list(self.history.keys()):
                    self.used_ids.append(body_id_for_skeleton[i])
                    self.history[body_id_for_skeleton[i]] = [None] * self.queue_size
                if self.queue_size >= MAX_QUEUE_SIZE:
                    self.history[body_id_for_skeleton[i]].pop(0)
                self.history[body_id_for_skeleton[i]].append(skeletons[i])
            if self.queue_size < MAX_QUEUE_SIZE:
                self.queue_size += 1

            # Manage delete
            if self.queue_size >= MAX_QUEUE_SIZE:
                for body_id in self.history:
                    
                    # Check None in all elements.
                    all_none = True
                    for e in self.history[body_id]:
                        if e is not None:
                            all_none = False 

                    if all_none: 
                        self.history.pop(body_id, None)
                        curr_body_ids.pop(curr_body_ids.index(body_id))
                        self.used_ids.pop(self.used_ids.index(int(body_id[1:])))

            # Manage not tracked
            body_ids_to_none = set(curr_body_ids).difference(set(body_id_for_skeleton))
            for body_id in body_ids_to_none:
                self.history[body_id].append(None)

            return self
        elif mode == "argmin":
            raise ValueError("argmin mode not implemented")
        else:
            raise ValueError("mode string not recognized")

    def get_history(self):
        if self.history is None:
            return []

        count_none_for_queue = [(body_id, len([1 for _ in self.history[body_id] if self.history[body_id] is None])) for body_id in self.history]
        body_ids_to_take = [body_id for body_id, count_none in count_none_for_queue if count_none <= COUNT_INVALID]

        return [{"keypoints": self.history[body_id][-1].tolist() if self.history[body_id][-1] is not None else [], "body_id": body_id} 
            for body_id in body_ids_to_take if body_id in self.history] if self.history else []


def test():
    data = [
        # Skeleton 1
        [
            [0, 0, 0], [], [], [3, 3, 3]
        ],
        # Skeleton 2
        [
            [1, 1, 1], [1, 1, 1], [], []
        ],
        # Skeleton 3
        [
            [1, 1, 1], [2, 2, 2], [], []
        ]
    ]
    skeletons_np = Skeleton.to_np(data)
    tf = TemporalFusion()
    print("Step 1: ", tf.run(skeletons_np).history)
    print("Step 2: ", tf.run(np.array([skeletons_np[0]])).history)
    print("Step 3: ", tf.run(np.array([skeletons_np[1]])).history)
    print("Step 4: ", tf.run(np.array([skeletons_np[2]])).history)
    data2 = [
        # Skeleton 1
        [
            [1, 1, 1], [1, 1, 1], [], []
        ],
        # Skeleton 2
        [
            [0, 0, 0], [], [], [3, 3, 3]
        ],
    ]
    skeletons_np = Skeleton.to_np(data2)
    print("Step 5: ", tf.run(skeletons_np).history)


if __name__ == '__main__':
    test()
