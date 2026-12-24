"""COMETH on calibrated RGB cameras: the input is the 2D pose of the people in each camera, without any depth."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from physics_aggregator import DynamicAggregator, log
from util import KEY_MESSAGE, GlobalOption

KEY_PEOPLE = "people2d"


class RayAggregator(DynamicAggregator):
    """
    A 2D point is a ray in space. The rays of each person are assigned to a model by their distance from its joints; the
    ones left are matched between cameras by their mutual distance, and triangulated into new models. mapIK then moves the
    models towards the rays, so it needs the pose prior (GlobalOption.COMETH_PRIOR).

    Input messages: {"timestamp", "frame_id", "people2d": [{"score", "keypoints": 18 x [u, v, confidence] or []}]}, with the
    lens distortion already removed. subscriber.camera_calibrations: {topic: (extrinsics 4x4 camera -> world, K 3x3)}.
    """

    confirm_cameras = 3     # two cameras may agree by chance: rays of different people cross
    MIN_SIN = 0.17          # sine of the smallest angle between two rays to triangulate a point (10 degrees)
    ANKLE_HEIGHT = 0.08     # m

    # Pairs of joints (indices in self.mapping) and longest distance between them (m)
    LIMBS = [((2, 0), .65), ((5, 8), .65), ((0, 10), .65), ((8, 11), .65), ((3, 6), .5), ((9, 4), .5), ((6, 7), .45), ((4, 1), .45),
             ((2, 5), .5), ((3, 9), .65), ((2, 3), .8), ((5, 9), .8)]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.prior is None:
            raise ValueError("2D input needs a prior on the poses: set [GENERAL] cometh-prior")
        self.up = GlobalOption.ARROW_UP * np.eye(3)[GlobalOption.HEIGHT_AXIS]
        self.confidences = {}       # of the joints of each person of the current step, by id() of its rays

    # ----------------- Rays -----------------
    def people_rays(self, message, calibration):
        """Directions (18 x 3, NaN if not seen) of the joints of each person of a camera."""
        E, K = (np.asarray(m, dtype=float) for m in calibration)
        people = []
        for p in message.get(KEY_PEOPLE, []):
            uv = np.array([k[:2] if k else [np.nan, np.nan] for k in p["keypoints"]], dtype=float)
            u = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ E[:3, :3].T
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            if np.isfinite(u[self.mapping, 0]).sum() >= GlobalOption.MINIMUM_POINTS_SKELETON:
                people.append(u)
                self.confidences[id(u)] = np.array([k[2] if len(k) > 2 else 1. for k in p["keypoints"]], dtype=float)[self.mapping]
        return people

    def center(self, camera):
        return np.asarray(self.subscriber.camera_calibrations[camera][0], dtype=float)[:3, 3]

    def model_distances(self, models, camera, people):
        """Median distance (m) of the joints of each model (rows) from the rays of each person (columns) of a camera, NaN if
        they share too few joints. The directions in which the model is uncertain count less."""
        x = np.array([m.pose for m in models])[:, None] - self.center(camera)       # models x 1 x K x 3
        u = np.array(people)[None][:, :, self.mapping]                              # 1 x people x K x 3
        weight = np.linalg.inv(np.eye(3) + np.array([m.keypoint_covariance for m in models]) / GlobalOption.COMETH_RAY_TOLERANCE**2)
        along = (x * u).sum(axis=-1)
        d = x - along[..., None] * u
        d = np.sqrt((np.einsum('mkij,mpkj->mpki', weight, d) * d).sum(axis=-1))
        d[~(along > 0)] = np.nan
        few = np.isfinite(d).sum(axis=-1) < 3
        d[few] = 0
        d = np.nanmedian(d, axis=-1)
        d[few] = np.nan
        return d

    def ray_distance(self, camera_a, a, camera_b, b):
        """Median distance (m) between the rays of the same joint in two cameras, NaN if they share too few joints."""
        a, b = a[self.mapping], b[self.mapping]
        base = self.center(camera_b) - self.center(camera_a)
        normal = np.cross(a, b)
        sin2 = (normal**2).sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            d = np.abs(normal @ base) / np.sqrt(sin2)
            # Distances of the closest points from the two cameras: both in front, not too far
            s = np.einsum('ij,ij->i', np.cross(base, b), normal) / sin2
            t = np.einsum('ij,ij->i', np.cross(base, a), normal) / sin2
            valid = sin2 > self.MIN_SIN**2
            d[valid & ~((s > 0.3) & (t > 0.3) & (s < 20) & (t < 20))] = 1.0
        d = d[valid]
        return float(np.median(d)) if len(d) >= GlobalOption.MINIMUM_POINTS_SKELETON else np.nan

    def triangulate(self, cameras, rays):
        """Joints (K x 3) closest to the rays of the cameras, NaN where fewer than two agree."""
        centers = np.array([self.center(c) for c in cameras])
        u = np.array(rays)[:, self.mapping]                     # cameras x K x 3
        used = np.isfinite(u[..., 0])
        u = np.where(used[..., None], u, 0)
        across = np.eye(3) - u[..., :, None] * u[..., None, :]
        towards = np.einsum('ckij,cj->cki', across, centers)
        points = np.full((len(self.mapping), 3), np.nan)
        todo = np.flatnonzero(used.sum(axis=0) >= 2)
        while len(todo):
            A = np.einsum('ck,ckij->kij', used[:, todo], across[:, todo])
            good = np.linalg.eigvalsh(A)[:, 0] >= 1 - np.sqrt(1 - self.MIN_SIN**2)
            todo, A = todo[good], A[good]
            x = np.linalg.solve(A, np.einsum('ck,cki->ki', used[:, todo], towards[:, todo])[..., None])[..., 0]
            error = np.linalg.norm(np.einsum('ckij,kj->cki', across[:, todo], x) - towards[:, todo], axis=-1)
            error[~used[:, todo]] = -1
            agree = error.max(axis=0, initial=-1) <= GlobalOption.COMETH_MAX_DISAGREEMENT
            points[todo[agree]] = x[agree]
            # The farthest ray is left out and the others tried again: with two rays there is no way to tell which one is wrong
            todo, worst = todo[~agree], error[:, ~agree].argmax(axis=0)
            used[worst, todo] = False
            todo = todo[used[:, todo].sum(axis=0) >= 2]
        return points

    # ----------------- One step -----------------
    def _getData(self):
        data = self.subscriber.get_skeletons_interval_timestamp(self.curr_time, self.window_to_select)
        if len(data) == 0:
            return None
        timestamps = self.get_timestamps(data)
        if len(timestamps) == 0 or any(t == -1 for t in timestamps):
            return {}
        now = max(timestamps)
        detections, self.confidences = {}, {}
        for (camera, _), messages in data.items():
            calibration = self.subscriber.camera_calibrations.get(camera)
            if calibration is None:
                log.w(f"Calibration of {camera} not received yet: camera ignored")
                continue
            detections[camera] = self.people_rays(messages[-1], calibration)

        for s in self.dynamic_skeletons:
            s.measurements, s.cameras, s.measurement_cameras = [], set(), []
        self.remove_lost(now)

        left = self.assign(detections)
        for cameras, rays, points in self.match_between_cameras(left) + self.stand_on_floor(left):
            model = self._add_model(rays[0], cameras[0])
            model.first_points = points
            for c, r in zip(cameras[1:], rays[1:]):
                self.add_measurement(model, c, r)

        for s in self.dynamic_skeletons:
            if s.measurements:
                dt = float((now - s.timestamp)/1000) if s.timestamp != 0 else self.delta_time
                s.last_timestamp, s.timestamp = s.timestamp, now
                s.hits += 1
                self.fit_model(s, dt=dt)
                self.confirm(s)
        self.merge_duplicates()

        fusion = []
        for s in self.dynamic_skeletons:
            if s.confirmed and s.pose is not None:
                con = np.full((18, 3), np.nan)
                con[self.mapping] = s.pose
                fusion.append({'keypoints': con.tolist(), 'body_id': s.name})
        return {KEY_MESSAGE: now, "con": fusion, "frame_ids": self.get_frame_ids(data)}

    @staticmethod
    def add_measurement(model, camera, rays):
        model.measurements.append(rays)
        model.cameras.add(camera)
        model.measurement_cameras.append(camera)

    def assign(self, detections):
        """Gives the people of each camera to the models they are closest to. Returns the others: [(camera, rays)]"""
        gate, left = GlobalOption.COMETH_RAY_DISTANCE, []
        models = [m for m in self.dynamic_skeletons if m.pose is not None]
        for camera, people in detections.items():
            if models and people:
                W = self.model_distances(models, camera, people)
                W = np.where(W <= gate, W, gate + 1)
            else:
                W = np.empty((len(models), len(people)))
            paired = {i: j for j, i in zip(*linear_sum_assignment(W)) if W[j, i] <= gate}
            for i, p in enumerate(people):
                if i in paired:
                    self.add_measurement(models[paired[i]], camera, p)
                else:
                    left.append((camera, p))
        return left

    def match_between_cameras(self, left):
        """
        Groups the people of different cameras whose rays meet. A group grows only if all its pairs agree, the best pairs
        first, and must triangulate to a body of plausible size. Returns [(cameras, rays, points)]
        """
        n = len(left)
        D = np.full((n, n), np.inf)
        for i in range(n):
            for j in range(i):
                if left[i][0] != left[j][0]:
                    d = self.ray_distance(*left[i], *left[j])
                    D[i, j] = D[j, i] = d if d <= GlobalOption.COMETH_RAY_MATCH else np.inf
        group = {i: [i] for i in range(n)}
        for i, j in zip(*np.unravel_index(np.argsort(D, axis=None), D.shape)):
            if not np.isfinite(D[i, j]):
                break
            a, b = group[i], group[j]
            if a is b or not np.isfinite(D[np.ix_(a, b)]).all():
                continue
            a.extend(b)
            for k in b:
                group[k] = a
        found, used = [], set()
        for g in {id(g): g for g in group.values()}.values():
            if len(g) < 2:
                continue
            cameras, rays = [left[i][0] for i in g], [left[i][1] for i in g]
            points = self.triangulate(cameras, rays)
            if self.plausible_body(points):
                found.append((cameras, rays, points))
                used.update(g)
        left[:] = [p for i, p in enumerate(left) if i not in used]
        return found

    def stand_on_floor(self, left):
        """
        A person seen by one camera only: where the ray of the lowest ankle meets the floor, upright and facing the camera.
        It is just a first guess of the distance. Returns [([camera], [rays], points)]
        """
        found = []
        for camera, rays in left if GlobalOption.COMETH_RAY_SINGLE else []:
            u, o = rays[self.mapping], self.center(camera)
            with np.errstate(invalid='ignore', divide='ignore'):
                feet = [(self.ANKLE_HEIGHT - o @ self.up) / (u[j] @ self.up) * u[j] for j in (self.RANKLE, self.LANKLE)
                        if (u[j] @ self.up) * (self.ANKLE_HEIGHT - o @ self.up) > 0]
            if not feet:
                continue
            foot = min(feet, key=np.linalg.norm)            # the ray of a raised foot meets the floor farther away
            facing = foot - (foot @ self.up) * self.up      # normal of the vertical plane of the person
            along = u @ facing
            points = o + u * np.where(along > 0, (foot @ facing) / along, np.nan)[:, None]
            if self.plausible_body(points):
                found.append(([camera], [rays], points))
        return found

    def plausible_body(self, x):
        seen = np.isfinite(x[:, 0])
        if seen.sum() < 6 or seen[[2, 3, 5, 9]].sum() < 2:
            return False
        height = x[seen] @ self.up
        length = np.array([np.linalg.norm(x[a] - x[b]) / longest for (a, b), longest in self.LIMBS])
        length = length[np.isfinite(length)]
        return height.min() > -0.3 and height.max() < 2.5 and np.mean(length < 1) > 0.8 and np.mean(length > 0.2) > 0.8

    def fit_model(self, s, dt=100):
        """The rays move the model; the points they triangulate to only give the length of the bones."""
        points = self.triangulate(s.measurement_cameras, s.measurements)
        if np.isfinite(points).any():
            self.s12.load_from_numpy(points, s.kps)
            s.load_from_BODY12(self.s12)
            s.estimate_scale()
        options = dict(dt=dt, up=self.up, **self.floor, **self.map_options)
        if s.pose is None:
            s.mapIK([s.first_points], [None], self.prior, **options)
        else:
            s.mapIK([m[self.mapping] for m in s.measurements], [self.center(c) for c in s.measurement_cameras], self.prior, rays=True,
                    confidences=[self.confidences[id(m)] for m in s.measurements], **options)
        s.pose = s.to_numpy().reshape(-1, 3)
        s.spread = s.keypoint_covariance.mean(axis=0) / GlobalOption.COMETH_RAY_TOLERANCE**2
