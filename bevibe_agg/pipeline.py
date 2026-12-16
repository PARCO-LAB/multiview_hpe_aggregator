"""The aggregator as three stages, shared by the live and the offline runner:

    InputDecoder (inputs.py)   MQTT (topic, payload) -> per-camera frames
    Pipeline.step_frame        frames -> one Step per due step (association, fusion, tracks: aggregator.py)
    OutputStage.message        Step -> output message (+ SMPL-X fit, smplx_fit.py)

Offline (offline.py) and the single-process live mode run them in sequence through Pipeline.feed; the live runner
(bevibe_aggregator.py) can run each one in its own process. The data passed between stages (Frame, Step) are plain
numpy arrays, so the result is the same either way.
"""
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import numpy as np

from .aggregator import Aggregator, Params, to_message
from .inputs import InputDecoder


@dataclass
class Step:
    """One output step: time, people [(body_id, xyz (18, 3), extra keypoints (8, 3) or None, body or None)], frame
    ids, and the ids of every live track (to drop the SMPL-X state of the ones gone). `body`: the SMPL-X pose of the
    skeleton fit (fusion.method = body), then output as it is instead of the closed-form IK."""
    t: float
    people: List[Tuple[int, np.ndarray, Optional[np.ndarray], Optional[dict]]]
    frame_ids: list
    alive: Set[int]


class OutputStage:
    def __init__(self, smplx_model: str = '', smplx_params=None):
        """`smplx_model`: path of SMPLX_NEUTRAL.npz; when set, each output person also gets its SMPL-X parameters."""
        self.smplx = None
        if smplx_model:
            from .smplx_fit import SmplxFitter
            self.smplx = SmplxFitter(smplx_model, smplx_params)
            self.smplx.warmup()

    def message(self, step: Step, smplx: bool = True) -> dict:
        """The output message of a step. `smplx=False` skips the SMPL-X fit (the live runner does it when it falls
        behind: the people then have no `smplx` field)."""
        fitted = None
        if self.smplx is not None and smplx:
            bodies = [(pid, b) for pid, _, _, b in step.people if b is not None]
            if bodies:
                fitted = self.smplx.from_poses(bodies)
            else:
                fitted = self.smplx.fit_many([(pid, xyz, ext) for pid, xyz, ext, _ in step.people])
                self.smplx.forget(step.alive)
        return to_message(step.t, [(pid, xyz) for pid, xyz, _, _ in step.people], step.frame_ids, fitted)


class Pipeline:
    def __init__(self, bases: List[str], params: Params, suffix: str = '/3d', source: str = 'auto',
                 min_conf: float = 0.0, min_joints: int = 5, smplx_model: str = '', smplx_params=None,
                 output: bool = True, body_model: Optional[str] = None):
        """`output=False`: no OutputStage here (the live runner has it in another process). `body_model`: the
        SMPL-X model for fusion.method = body (default: smplx_model)."""
        self.decoder = InputDecoder(bases, suffix, source, min_conf, min_joints)
        self.agg = Aggregator(params, body_model=smplx_model if body_model is None else body_model)
        self.output = OutputStage(smplx_model, smplx_params) if output else None

    def topics(self) -> List[str]:
        return self.decoder.topics()

    def feed(self, topic: str, msg, smplx: bool = True, clock=None, arrival_ms: Optional[float] = None) -> Optional[dict]:
        """One input message; returns the output message when a step is due. `clock` (clock.ClockAlign, live only)
        realigns the camera clocks from the arrival time `arrival_ms`."""
        frame = self.decoder.feed(topic, msg)
        if frame is not None and clock is not None:
            frame = clock.apply(frame, arrival_ms)
        if frame is None:
            if topic.endswith('/meta'):
                self.agg.centers = self.decoder.centers()
            return None
        return self.feed_frame(frame, smplx)

    def feed_frame(self, frame, smplx: bool = True) -> Optional[dict]:
        """A decoded frame (InputDecoder, possibly in another process); returns the output message when a step is
        due."""
        step = self.step_frame(frame)
        return None if step is None else self.output.message(step, smplx)

    def step_frame(self, frame) -> Optional[Step]:
        self.agg.add_frame(frame)
        if not self.agg.due(frame.t):
            return None
        people, frame_ids = self.agg.step(frame.t)
        return Step(frame.t, [(pid, xyz, None if np.isnan(tr.ext).all() else tr.ext.copy(), tr.body)
                              for pid, xyz, tr in people], frame_ids, {tr.id for tr in self.agg.tracks})
