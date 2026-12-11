# Recordings of the new edge node (BeFine validation, take `s0_lift`)

The recordings are not in git (do not commit or push them): on parco06 they are in this folder, elsewhere
regenerate them with the command below.

One inference run per camera (`mqtt_maeve_cpp/tool/record.py`, preset `lightweight`, 2026-12-11), world frame of the
Vicon set (metres, Z up), timestamps in ms from the recording (the three cameras are synchronised). Files of the same
camera come from the same run: the points in `_new.json` are the keypoints in `_smplx.json`.

| File | Edge topic (`format=both`) | Content |
|---|---|---|
| `nxN_s0_lift_new.json` | `befine/jetsonzedXX/3d` (old format) | JSON list, `{"continuousState": [18 x [x,y,z] or []], "frame_id", "timestamp", "timestamp_pub"}` |
| `nxN_s0_lift_smplx.json` | `.../3d/smplx` | JSON list of format v1 frame messages: `people[]` with `id`, `score`, `pelvis`, `global_orient`, `body_pose` (63), hand/jaw poses, `betas` (16), `expression`, `joints` (55 x 3), `keypoints` (26 Halpe x [x,y,z,confidence] or null) |
| `nxN_meta.json` | `.../3d/meta` (retained) | one object: `joint_names`, `keypoint_names`, `extrinsics`, SMPL-X settings, camera `K` |

The message format is documented in `mqtt_maeve_cpp/README.md` (§ MQTT interface). Replay all of them with
`bench/run.sh vicon <label> nx4_new nx5_new nx6_new befine/nxN/3d/smplx=... befine/nxN/3d/meta=...` (see `bench/run.sh`).

Regenerate (parco06 GPU, ~3 min per camera from the NAS):

```bash
cd /home/emartini/mqtt_maeve_cpp
V=~/nas/BEFINE/validation_04_02_2022
python tool/record.py --frames $V/images/nx4 --extrinsics $V/nx4/extrinsics_final.txt --node nx4 \
    --smplx-model <SMPLX_NEUTRAL.npz> --models-dir <models> --preset lightweight \
    --out nx4_s0_lift_new.json --out-smplx nx4_s0_lift_smplx.json --out-meta nx4_meta.json
```

TensorRT is not bit-exact between runs: a new recording differs from these by a few cm on some frames.
