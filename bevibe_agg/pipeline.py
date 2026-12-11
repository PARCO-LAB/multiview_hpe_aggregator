"""Decoder + aggregator (+ SMPL-X fit): MQTT (topic, payload) in, output messages out. Shared by the live and the
offline runner."""
from typing import List, Optional

from .aggregator import Aggregator, Params, to_message
from .inputs import InputDecoder


class Pipeline:
    def __init__(self, bases: List[str], params: Params, suffix: str = '/3d', source: str = 'auto',
                 min_conf: float = 0.0, min_joints: int = 5, smplx_model: str = '', smplx_params=None):
        """`smplx_model`: path of SMPLX_NEUTRAL.npz; when set, each output person also gets its SMPL-X parameters."""
        self.decoder = InputDecoder(bases, suffix, source, min_conf, min_joints)
        self.agg = Aggregator(params)
        self.smplx = None
        if smplx_model:
            from .smplx_fit import SmplxFitter
            self.smplx = SmplxFitter(smplx_model, smplx_params)

    def topics(self) -> List[str]:
        return self.decoder.topics()

    def feed(self, topic: str, msg, smplx: bool = True) -> Optional[dict]:
        """One input message; returns the output message when a step is due. `smplx=False` skips the SMPL-X fit of
        this step (the live runner does it when it falls behind: the people then have no `smplx` field)."""
        frame = self.decoder.feed(topic, msg)
        if frame is None:
            if topic.endswith('/meta'):
                self.agg.centers = {n: c.center for n, c in self.decoder.cams.items()}
            return None
        self.agg.add_frame(frame)
        if not self.agg.due(frame.t):
            return None
        people, frame_ids = self.agg.step(frame.t)
        fit, smplx = smplx, None
        if self.smplx is not None and fit:
            smplx = {pid: self.smplx.fit(pid, xyz, tr.ext) for pid, xyz, tr in people}
            self.smplx.forget({tr.id for tr in self.agg.tracks})
        return to_message(frame.t, people, frame_ids, smplx)
