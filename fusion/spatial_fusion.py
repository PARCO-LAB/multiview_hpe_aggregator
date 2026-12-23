"""

"""

import warnings

from util.log import Log
warnings.filterwarnings("ignore")

import math
import numpy as np
from sklearn.cluster import DBSCAN, OPTICS, MeanShift, AffinityPropagation, AgglomerativeClustering
import scipy.cluster.hierarchy as hcluster
from sklearn.preprocessing import StandardScaler

from util.ctyping import *
from util.constant import *
from util import GlobalOption

from skeleton import Skeleton

# from keypoints list: (rhip, rshoulder), (lhip, lshoulder)
KEYPOINT_COUPLES = [(4, 10), (3, 9)]
# KEYPOINT_COUPLES = [(0, 2), (3, 4)]

log = Log(__name__, enable_console=True, enable_file=False)

def distance(s1: SkeletonSingle, s2: SkeletonSingle) -> float:
    same_camera = any([q in s2.queues_s for q in s1.queues_s])
    if same_camera:
        return float('inf')
    
    new_s = np.empty_like(s1.person)
    nan_s1 = np.isnan(s1.person)
    nan_s2 = np.isnan(s2.person)

    new_s[:] = Skeleton.fusion(np.array([s1.person, s2.person]), None, func=np.nanmedian)
    new_s[~nan_s1 & nan_s2] = s1.person[~nan_s1 & nan_s2]
    new_s[nan_s1 & ~nan_s2] = s2.person[nan_s1 & ~nan_s2]

    # use only some keypoints for calculating center point
    if GlobalOption.SpatialFusion.USE_PARTIAL_JOINTS_FOR_FUSION:
        log.d("using partial joints check")
        new_s = new_s[GlobalOption.SpatialFusion.PARTIAL_JOINTS,:]
        s1p = s1.person[GlobalOption.SpatialFusion.PARTIAL_JOINTS,:].copy()
        s2p = s2.person[GlobalOption.SpatialFusion.PARTIAL_JOINTS,:].copy()
    
    # in case we want to use full skeleton OR the partial joints didn't match,
    # use the full skeleton!
    if not GlobalOption.SpatialFusion.USE_PARTIAL_JOINTS_FOR_FUSION \
        or np.all(np.isnan(s1p.ravel())) or np.all(np.isnan(s2p.ravel())):
        log.d("using full joints check")
        new_s = new_s[:,:]
        s1p = s1.person[:,:].copy()
        s2p = s2.person[:,:].copy()

    new_skeleton = Skeleton.remove_nan(s1.person-s2.person)
    if new_skeleton.shape[0] == 0:
        # 0 point in common, it should be different people? Don't decide in the 
        # metric!
        pass
        # return float('inf')

    new_s_center = Skeleton.center(new_s)
    s1_center = Skeleton.center(s1p)
    s2_center = Skeleton.center(s2p)
    
    dist_s1 = np.linalg.norm(new_s_center-s1_center)
    dist_s2 = np.linalg.norm(new_s_center-s2_center)
    log.d(f"distances calculated: {dist_s1} and {dist_s2}")
    return max(dist_s1, dist_s2)# type: ignore  # we know for sure it is a float

class CustomClustering():
    def __init__(self, max_distance, inner_creation=False):
        self.max_distance = max_distance
        self.labels_ = []
        self.master = inner_creation
        if(inner_creation):
            self.c = CustomClustering(max_distance=max_distance, inner_creation=False)

    def fit(self, skeletons: People):
        my_skeleton = []
        new_labels = []
        
        for s1 in skeletons:
            min_idx = -1 
            min_d = float('inf')
            for i, s2 in enumerate(my_skeleton):
                d = distance(s1, s2)
                log.d(f"Computed distance from s1 and s2: {d}")
                if d <= self.max_distance and d < min_d:
                    min_d = d
                    min_idx = i
            if min_idx == -1:
                # no skeleton close enough!
                log.d(f"Creating new skeleton from queue: [{','.join(s1.queues_s)}]")
                my_skeleton.append(SkeletonSingle(s1.person.copy(),s1.queues,s1.queues_s))
                new_labels.append(len(new_labels))
            else:
                s2 = my_skeleton[min_idx]

                log.d(f"Aggregating skeleton from queues [{','.join(s1.queues_s)}] to existing skeleton from queues: {','.join(s2.queues_s)}")
                s = np.array([s1.person, s2.person])
                s2.person = Skeleton.fusion(s, None)
                s2.queues.extend(s1.queues)
                s2.queues_s.extend(s1.queues_s)
                new_labels.append(new_labels[min_idx])
                # merge skeleton!
                pass
        for i, s in enumerate(new_labels):
            self.labels_.extend([s] * skeletons[i].person.shape[0])
        
        # perform another clustering on cleaner data!
        if(self.master):
            self.c.fit(skeletons)
            return self.c
        
        return self

class SpatialFusion:
    @staticmethod
    def feature_extraction(skeletons_in: People):
        skeletons = np.array([s.person for s in skeletons_in])

        # Calculate centers for the skeletons
        centers = Skeleton.center(skeletons)
        # index_camera
        camera_indexes = np.array([s.queues[0] for s in skeletons_in])
        # series of indexes to track people
        people_indexes = np.array([i for i, s in enumerate(skeletons_in)])
        # Calculate shapes
        shapes = []
        for couple in KEYPOINT_COUPLES:
            shapes.append(Skeleton.dist(skeletons[:, couple[0]], skeletons[:, couple[1]]))
        with np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            shapes_mean = np.nan_to_num(np.nanmean(np.array(shapes), axis=0))

        # add columns to the joint section (so to have [x, y, z, ...]) for easy clustering
        num_kps = skeletons.shape[-2]
        skeletons = np.insert(skeletons, skeletons.shape[-1],
                              np.array([centers] * num_kps).transpose(), axis=-1)
        skeletons = np.insert(skeletons, skeletons.shape[-1],
                              np.array([shapes_mean] * num_kps).transpose(), axis=-1)
        skeletons = np.insert(skeletons, skeletons.shape[-1],
                              np.array([people_indexes] * num_kps).transpose(), axis=-1)
        skeletons = np.insert(skeletons, skeletons.shape[-1],
                              np.array([camera_indexes] * num_kps).transpose(), axis=-1)
        return skeletons

    @staticmethod
    def remove_infinity(skeletons: People):
        skeletons_clean = []
        for i, skeleton in enumerate(skeletons):
            skeleton_clean = []
            for joint in skeleton.person:
                if np.any(joint > 300.0):
                    skeleton_clean.append([np.nan]*3)
                else:
                    skeleton_clean.append(joint)
            skeletons_clean.append(SkeletonSingle(
                np.array(skeleton_clean),
                skeleton.queues,
                skeleton.queues_s
            ))

        return skeletons_clean

    @staticmethod
    def run(skeletons : People, cameras=None, mode=GlobalOption.SpatialFusion.MODE) -> People:
        skeletons = SpatialFusion.remove_infinity(skeletons)
        valid_kps_count = Skeleton.count_valid(skeletons)

        # Filter skeletons for kps amount. At the moment done in skeleton retrieval too
        skeletons_valid = [(s, valid_kps_count[i]) for i, s in enumerate(skeletons) if valid_kps_count[i] >= GlobalOption.MINIMUM_POINTS_SKELETON]
        if len(skeletons_valid) == 0:
            return []
        skeletons, valid_kps_count = zip(*skeletons_valid) #type:ignore  #result is correct, seems issue #500 of pyright

        # # Remove for shape (i.e.: person taller than 3 meter and so on.) Deactivated for now
        # skeletons_within_shape = []
        # valid = []
        # for i, skeleton in enumerate(skeletons):
        #     s = Skeleton.remove_nan(skeleton.person)
        #     if s.shape[0] > 0:
        #         min_skeleton = np.min(s, axis=0)
        #         max_skeleton = np.max(s, axis=0)
        #         # if max_skeleton[0] - min_skeleton[0] < 2.0 and max_skeleton[1] - min_skeleton[1] < 2.0 and max_skeleton[2] - min_skeleton[2] < 3.0 and max_skeleton[2] - min_skeleton[2] > 0.7 and max_skeleton[2] < 2.70:
        #         skeletons_within_shape.append(skeleton)
        #         valid.append(valid_kps_count[i])
        # if len(skeletons_within_shape) == 0:
        #     return []
        # skeletons = skeletons_within_shape
        # valid_kps_count = valid 

        # Remove keypoint outliers. Done by setting nan to point outside radius
        for skeleton in skeletons:
            d = Skeleton.dist_center(np.array([skeleton.person]), np.median)
            # d is a 1x16 vector encoding distance from center point!
            mask = np.argwhere(d > GlobalOption.SpatialFusion.max_distance_from_center)
            # mask is now an Nx2 vector, where column 0 will always be 0 (cause index of skeleton)
            # due to previous implementation, and second will be the index of depth too far
            skeleton.person[mask[:, 1]] = np.array([np.nan] * skeleton.person.shape[-1])
        
        skeletons_np = np.array([s.person for s in skeletons])
        skeletons_shape = list(skeletons_np.shape)
        skeletons_shape[-1] += 1  # with labels
        label_idx = skeletons_shape[-1] - 1

        # Preprocessing
        data_preprocessed = SpatialFusion.feature_extraction(skeletons)
        # data_preprocessed = skeletons_np
        data_reshape = data_preprocessed.reshape((-1, data_preprocessed.shape[-1]))
        data = Skeleton.remove_nan(data_reshape)
        if (data.shape[0] == 0):
            return []

        def custom_distance(p1, p2):
            # assumption: p1 and p2 are points N-D with
            # - x
            # - y
            # - z
            # - xc
            # - yc
            # - zc
            # - par2 (?)
            # - person id
            # - camera id 
            # NEVER EVER cluster two people with differnet ID and same camera together!
            if(p1[-1] == p2[-1] and p1[-2] != p2[-2]):
                return float('inf')
            # return np.linalg.norm(p1-p2)
            # return np.linalg.norm(p1[2:5]-p2[2:5])
            return np.linalg.norm(p1[3:5,7]-p2[3:5,7])
        
        average_kps_count = np.mean(np.array(valid_kps_count))
        # min_samples = max(int(average_kps_count / 2), 1)
        min_samples = 4
        min_eps = 0.4
        if mode == "dbscan":      
            average_dist_center = Skeleton.dist_center_mean(skeletons_np)
            min_eps = max(average_dist_center, min_eps)
            cl = DBSCAN(eps=min_eps, metric=custom_distance, min_samples=min_samples).fit(data)
        elif mode == 'optics':
            cl = OPTICS(eps=min_eps, metric=custom_distance,min_samples=min_samples).fit(data)
        elif mode == 'meanshift':
            cl = MeanShift(bandwidth=2).fit(data)
        elif mode == 'affinity':          
            cl = AffinityPropagation().fit(data)     
        elif mode == 'agglomerative':
            cl = AgglomerativeClustering(distance_threshold=min_eps, n_clusters=None).fit(data)
        elif mode == 'custom':
            cl = CustomClustering(GlobalOption.SpatialFusion.MAX_DISTANCE_TO_AGGREGATE).fit(skeletons)
            # trick to get it working due previous code: select only the labels
            # corresponding to the rows of skeletons which has not nan!
            label = np.array(cl.labels_)
            label = label[np.where(~np.isnan(data_reshape).any(axis=-1))]
            cl.labels_ = label.tolist()
        else:
            raise ValueError("mode string not recognized")
        
        labels = cl.labels_

        skeletons_np = skeletons_np.reshape((-1, skeletons_np.shape[-1]))
        nan = np.isnan(skeletons_np).any(axis=-1)
        skeletons_np = np.insert(skeletons_np, skeletons_np.shape[-1],
                              [np.nan] * data_reshape.shape[0], axis=-1)
        skeletons_np[~nan, label_idx] = labels

        # Remove outliers obtained from clustering
        # outliers = skeletons[:, label_idx] == -1
        # skeletons[outliers] = np.array([np.nan] * skeletons_shape[-1])

        skeletons_np = skeletons_np.reshape(skeletons_shape)
        skeletons_np = np.delete(skeletons_np, label_idx, axis=-1)

        accumulate_count = 0
        clusters = []
        for skeleton_valid_kps_count in valid_kps_count:
            skeleton_labels = labels[accumulate_count:accumulate_count + skeleton_valid_kps_count]#type:ignore # because pyright bug
            skeleton_labels = [e for e in skeleton_labels if e != -1]
            if len(skeleton_labels) != 0:
                clusters.append(math.ceil(np.mean(skeleton_labels)))
            else:
                clusters.append(-1)
            accumulate_count += skeleton_valid_kps_count #type:ignore # because pyright bug
        if len(clusters) == 1:
            clusters = [0]

        merged_skeletons = []
        # for cluster in set([e for e in clusters if e != -1]): # Remove skeleton outliar from clustering
        for cluster in set([e for e in clusters]):
            indexes_of_cluster = np.argwhere(np.array(clusters) == cluster).flatten()
            if indexes_of_cluster.shape[0] == 1:
                merged_skeletons.append(skeletons_np[indexes_of_cluster[0]])
            else:
                merged_skeletons.append(Skeleton.fusion(skeletons_np[indexes_of_cluster], cameras))
        
        return [SkeletonSingle(s, [-1], ['camera']) for s in merged_skeletons]

def test():
    data = [
        # Skeleton 1
        [
            [4, 4, 4], [], [], [4, 4, 4], [5, 5, 5], [5, 5, 5], []
        ],
        # Skeleton 2
        [
            [1, 1, 1], [], [1, 1, 1], [], [5, 5, 5], [5, 5, 5], []
        ],
        # Skeleton 3
        [
            [2, 2, 2], [], [2, 2, 2], [], [5, 5, 5], [5, 5, 5], []
        ],
        # Skeleton 3
        [
            [2, 2, 2], [], [2, 2, 2], [], [5, 5, 5], [5, 5, 5], []
        ],
        # Skeleton 4
        [
            [5, 5, 5], [5, 5, 5], [], [], [5, 5, 5], [5, 5, 5], [10, 10, 10]
        ]
    ]
    skeletons_np = Skeleton.to_np_old(data)
    print(skeletons_np)
    clusters, fusion = SpatialFusion.run(skeletons_np)
    print("Assigned clusters: ", clusters)
    print("Fusion result: \n", fusion)


if __name__ == '__main__':
    test()
