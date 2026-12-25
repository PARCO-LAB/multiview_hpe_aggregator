"""COMETH on calibrated RGB cameras: the input is the 2D pose of the people in each camera, without any depth."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from COMETH.COMETH import parameters as P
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
    ANKLE_HEIGHT = 0.1      # m, of a foot on the floor

    # Pairs of joints (indices in self.mapping) and longest distance between them (m)
    LIMBS = [((2, 0), .65), ((5, 8), .65), ((0, 10), .65), ((8, 11), .65), ((3, 6), .5), ((9, 4), .5), ((6, 7), .45), ((4, 1), .45),
             ((2, 5), .5), ((3, 9), .65), ((2, 3), .8), ((5, 9), .8)]

    # One camera only (COMETH_RAY_SINGLE). Usual distances between the middle points of two sets of joints (m)
    TORSO = [9, 3, 5, 2]    # shoulders, hips
    SIZES = [((9, 3), (5, 2), .50), ((5,), (8,), .42), ((2,), (0,), .42), ((8,), (11,), .42), ((0,), (10,), .42), ((9,), (4,), .29),
             ((3,), (6,), .29), ((4,), (1,), .25), ((6,), (7,), .25), ((9,), (3,), .34)]
    LIMBS_SD = (0.3, 0.15)  # error of the distance told by the limbs, relative: size of the person not known yet, known
    FOOT_SD = (0.03, 0.006) # of a foot on the floor: height of the ankle (m), direction of its ray (rad)
    UPRIGHT_SD = (0.1, 0.5) # m, horizontal distance between the feet and the torso: standing, otherwise
    UPRIGHT = (0.75, 1.15)  # m, height of the hips of a standing person
    SIZE_STEPS = (15, 900)  # steps to know the size of a person, and those remembered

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

    # ----------------- A person seen by one camera only -----------------
    def distance(self, camera, rays, size=None):
        """
        Where a person seen by one camera is, from two clues. The ray of an ankle meets the floor where the foot is: it does not
        matter who the person is, but only the feet are there; the torso is above them if the person stands. The apparent length
        of the limbs tells the distance of the whole body for a person of known size (1 = usual, None = not known): a limb seen from
        one end looks shorter, so the longest ones count.
        Returns horizontal distance (m) of the torso, its standard deviation, those of the ankles (R, L; NaN if it does not touch the
        floor) and the logarithm of the size of the person if the feet tell it. None if there is not enough to say.
        """
        u = rays[self.mapping]
        torso = u[self.TORSO][np.isfinite(u[self.TORSO, 0])]
        if not len(torso):
            return None
        torso = torso.mean(axis=0)
        axis = np.asarray(self.subscriber.camera_calibrations[camera][0], dtype=float)[:3, 2]
        x = u / (u @ axis)[:, None]
        ahead = self.flat(torso) / (torso @ axis)                           # horizontal distance per metre of depth
        limbs = [length / max(np.linalg.norm(x[list(a)].mean(axis=0) - x[list(b)].mean(axis=0)), 1e-3) for a, b, length in self.SIZES]
        limbs = np.sort([z for z in limbs if np.isfinite(z)])
        if len(limbs) < 2 or ahead < 0.2:
            return None
        usual = limbs[0]**.17 * limbs[1]**.83 * ahead
        mean, sd = usual * (size or 1), usual * (size or 1) * self.LIMBS_SD[size is not None]

        above = self.center(camera) @ self.up - self.ANKLE_HEIGHT
        ankles, ankles_sd, learned = np.full(2, np.nan), np.full(2, np.nan), None
        for i, j in enumerate((self.RANKLE, self.LANKLE)):
            if u[j] @ self.up < -.02 and above > 0:
                ankles[i] = -above / (u[j] @ self.up) * self.flat(u[j])
        if np.isfinite(ankles).any():
            ankles[ankles > 1.15 * np.nanmin(ankles)] = np.nan              # the ray of a raised foot meets the floor farther away
            foot = np.nanmean(ankles)
            ankles_sd = np.hypot(self.FOOT_SD[0] * ankles / above, self.FOOT_SD[1] * ankles**2 / above)
            hips = np.nanmean(u[self.TORSO[2:]], axis=0)
            hips = self.center(camera) @ self.up + (hips @ self.up) * foot / self.flat(hips) if np.isfinite(hips).all() else np.nan
            standing = self.UPRIGHT[0] < hips < self.UPRIGHT[1]
            feet_sd = np.hypot(np.nanmean(ankles_sd), self.UPRIGHT_SD[not standing])
            if abs(foot - mean) > 3 * np.hypot(sd, feet_sd):                # not its feet, or not on this floor
                ankles[:] = np.nan
            else:
                learned = np.log(foot / usual) if standing else None
                w = np.array([sd, feet_sd])**-2.
                mean, sd = (w @ [mean, foot]) / w.sum(), w.sum()**-.5
        return mean, sd, ankles, ankles_sd, learned

    def flat(self, v):
        """Length of the horizontal part"""
        return np.linalg.norm(v - (v @ self.up) * self.up)

    def facing_plane(self, camera, rays, distance):
        """Points of the rays on the vertical plane that faces the camera, at that distance of the torso."""
        u = rays[self.mapping]
        facing = np.nanmean(u[self.TORSO], axis=0)
        facing = facing - (facing @ self.up) * self.up
        along = u @ (facing / np.linalg.norm(facing))
        return self.center(camera) + u * np.where(along > 0, distance / np.where(along > 0, along, 1), np.nan)[:, None]

    def stand_on_floor(self, left):
        """New models for the people that only one camera sees, upright and facing it. Returns [([camera], [rays], points)]"""
        found = []
        for camera, rays in left if GlobalOption.COMETH_RAY_SINGLE else []:
            where = self.distance(camera, rays)
            if where is not None:
                points = self.facing_plane(camera, rays, where[0])
                if self.plausible_body(points):
                    found.append(([camera], [rays], points))
        return found

    def distance_rays(self, s):
        """
        What tells how far is the person of a model seen by one camera only, as one more camera beside it: its rays, with a
        large error, cross those of the real one at the right distance. Also learns the size of a person never triangulated.
        Returns [(rays, center, confidences)]
        """
        camera, rays = s.measurement_cameras[0], s.measurements[0]
        triangulated, sizes, scales = np.isfinite(s.height_history.valid_mean()), getattr(s, 'sizes', []), s._nimble.getBodyScales()
        known = triangulated or len(sizes) >= self.SIZE_STEPS[0]
        where = self.distance(camera, rays, float(np.mean(scales)) if known else None)
        if where is None:
            return []
        distance, sd, ankles, ankles_sd, size = where
        if size is not None and not triangulated:
            s.sizes = sizes = sizes[-self.SIZE_STEPS[1]:] + [size]
            size = float(np.clip(np.exp(np.median(sizes)), .85, 1.15))
            if len(sizes) >= self.SIZE_STEPS[0] and abs(size - np.mean(scales)) > .005:
                s._nimble.setBodyScales(np.full_like(scales, size))
        points = self.facing_plane(camera, rays, distance)
        aside = np.asarray(self.subscriber.camera_calibrations[camera][0], dtype=float)[:3, 0]
        center = np.nanmean(points[self.TORSO], axis=0) - 5 * aside
        virtual = np.full_like(points, np.nan)
        virtual[self.TORSO] = points[self.TORSO] - center
        error = np.full(len(points), 2 * sd)                                # that of the mean of four is half of it
        for i, j in enumerate((self.RANKLE, self.LANKLE)):
            if np.isfinite(ankles[i]):
                u = rays[self.mapping[j]]
                virtual[j], error[j] = self.center(camera) + u * ankles[i] / self.flat(u) - center, ankles_sd[i]
        virtual /= np.linalg.norm(virtual, axis=1, keepdims=True)
        # The standard deviation of a target is MAP_KEYPOINT_SD / confidence^MAP_CONFIDENCE_POWER
        return [(virtual, center, np.minimum((P.MAP_KEYPOINT_SD / error)**(1 / P.MAP_CONFIDENCE_POWER), 1))]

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
        if s.pose is None:
            s.mapIK([s.first_points], [None], self.prior, dt=dt)
        else:
            views = [(m[self.mapping], self.center(c), self.confidences[id(m)]) for m, c in zip(s.measurements, s.measurement_cameras)]
            seen = np.isfinite([v[0][:, 0] for v in views]).sum(axis=0)
            if GlobalOption.COMETH_RAY_SINGLE and len(views) == 1:
                views += self.distance_rays(s)
            rays, centers, confidences = zip(*views)
            s.mapIK(list(rays), list(centers), self.prior, dt=dt, rays=True, confidences=list(confidences))
            s.keypoint_views = seen
        s.pose = s.to_numpy().reshape(-1, 3)
        s.spread = s.keypoint_covariance.mean(axis=0) / GlobalOption.COMETH_RAY_TOLERANCE**2
