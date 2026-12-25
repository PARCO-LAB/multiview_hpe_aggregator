# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

**Read `ISTRUCTIONS.md` first** (Italian). It is the authoritative, detailed context: the production system, related repos, data locations, how to publish/deploy, the current goal, and the rules. This file is a short summary of it plus code orientation. Update `ISTRUCTIONS.md` when you learn something that changes it.

## What this is

Multi-view 3D human pose aggregator for the ICE lab (OPERA/BeFine project). Edge nodes (Jetson + ZED) publish per-camera 3D skeletons over MQTT. This service fuses them into one set of world-frame skeletons and publishes them on Kafka (`opera_data_human_pose_aggregator`), which `befine-viewer` and the OPERA consumers read.

`master` is the single working branch (since 2026-12-23, merge of `unify-main`): COMETH and standard aggregators working live, the new `bevibe_agg/`, and the benchmark tools. Work on feature branches from `master`. **The Kafka output format must stay unchanged**: `{"timestamp", "con": [{"keypoints": 18x3, "body_id"}], "frame_ids"}`, with the 18-joint order of `util/constant.py: Joints`.

## Environment

- Python 3.10 in the existing `.venv` (numba 0.56.4 added for the new aggregator's SMPL-X solver; it does not change numpy/scipy). Always use `.venv/bin/python`. Versions are pinned for COMETH (torch 1.13.1 CPU, nimblephysics 0.10.36, cvxpy 1.2.1, numpy 1.21.6, scipy 1.10.1, paho-mqtt 1.6.1). Other versions crash `DynamicSkeleton()` or break cvxpy. Use the `uv` recipe in `ISTRUCTIONS.md` §5 if the venv has to be rebuilt. `requirements.txt` is unpinned and is only used by the Dockerfiles.
- `./COMETH` is a separate git clone that git ignores (`PARCO-LAB/COMETH`). `physics_aggregator.py` supports both `a5593b0` and `origin/main` `66ea904`; the current code was measured with both. `a30895c` is the COMETH revision closest to production v6. Keep the `.venv` versions pinned.

## Commands

There is no unit test suite or linter. `test_filter.py` and `test_butter.py` are scratch scripts. Validation is done with **benches** that replay edge-node recordings over MQTT in real time through `bench/run.sh <bench> <label> <cam files...> [topic=file ...]` (needs Docker; full commands in `ISTRUCTIONS.md` §6.1 and §6.4):

- `vicon`: one person, Vicon ground truth (`s0_lift`, cameras nx4–nx6). It measures precision. Score it with `../mqtt_maeve_cpp/tool/eval_aggregator.py`.
- `panoptic`: CMU Panoptic `170407_haggling_a1`, up to 3 people, Kinects 6–10. It measures association and tracking. Score it with `../mqtt_maeve_cpp/tool/eval_multi.py`, which reports DetRe/DetPr, ID switches, MOTA and the error.
- `h36m_s9`, `h36m_s11`, `shelf`: generalisation benches (RGB-only cameras, other estimators, other ground truth), built by `bench/make_h36m.py` and `bench/make_shelf.py`. Use them to check, never to tune: an engine must beat the best single camera and the plain mean on all of them. `multip_aggregator.py` limits the maths libraries to one thread: keep it, more threads make COMETH lose people live. Details and first results in `ISTRUCTIONS.md` §6.5.
- Same scenes, other pose networks: `bench/make_estimators.py` writes `<cam>_<net>` recordings (`yolo26s`, `vitpose`, `multihmr`) for `vicon` and `panoptic*`. Use them with `bench/sweep.py --src <net>` and `bench/panoptic_all.sh <label> <net>`. Results in `ISTRUCTIONS.md` §6.6.

```bash
D=bench/panoptic/data; NEW=""; for n in 6 7 8 9 10; do NEW="$NEW $D/k${n}_new.json.gz"; done
bench/run.sh panoptic wip-new $NEW                       # working tree (uncommitted changes included)
REV=346fd94 RAW3D=1 bench/run.sh panoptic prod-new $NEW  # production-equivalent chain
# env: RAW3D, CONVERT, AGGREGATOR=cometh|standard, AGG_ARGS, IMAGE, REV (see header of bench/run.sh)
.venv/bin/python ../mqtt_maeve_cpp/tool/eval_multi.py --gt $D/gt.json.gz --aggregated wip-new=bench/out/panoptic/wip-new_agg.jsonl
```

- **Recordings:** each camera has old-format recordings (`*_new.json[.gz]`, topic `befine/<cam>/3d`), plus `*_smplx.json[.gz]` and `*_meta.json` for the `format=both` streams. The SMPL-X streams are passed as extra `befine/<cam>/3d/smplx=<file>` pairs. Recordings live in `bench/*/data/`; they are git-ignored and must never be committed or pushed.
- **Output:** results go to `bench/out/<bench>/`.
- **Variance:** a run takes 30 s (Vicon) or 60 s (Panoptic) and varies by about 1 cm between runs, so compare several runs.
- **Reference numbers:** `ISTRUCTIONS.md` §6.2 and §6.4. The baseline to beat is the 2023 aggregator without 2.5D (`REV=117e047 CONVERT=false`): 5.8 cm on Vicon, and 3.7 cm with 7 ID switches on Panoptic.

Run live:
```bash
.venv/bin/python multip_aggregator.py --config defconfig.ini --subscriber mqtt --publisher kafka|mqtt \
    --aggregator cometh|standard [--enable-filter] --log INFO
```

Offline from JSON files (Panoptic experiments): `sync_aggregator.py --sources <f1.json ...> --topics <t1 ...> --output out.json`. The other `sync_*_aggregator.py` scripts take the same arguments.

Docker images: `Dockerfile.ice.x86` is used for production (x86, on the ICE Kubernetes cluster), and `Dockerfile.x86` / `Dockerfile.arm` are the other builds. Registries and pushing are covered in `ISTRUCTIONS.md` §7.

## Architecture

The flow is: subscriber → aggregator loop → publisher. `multip_aggregator.py` wires the three together from an INI config (`[SUBSCRIBE-COMMUNICATION]` with `topic` as a JSON list, `[PUBLISH-COMMUNICATION]`, `[GENERAL] step-init/window`). CLI flags override the communicator types.

- **Communicators** (`communication/`) share an informal interface, with no base class: `start()`, `event`, `get_skeletons_interval*()`, `get_first_timestamps()`, `publish()`, `set_config_options()`, `last_msg_timestamp`. MQTT has one queue per topic; live, its timestamp getter returns the latest message of every queue and drops older ones (production v6 behaviour). `BasicJsonCommunication` instead pops only the heads equal to the earliest timestamp, which suits the resampled offline files but would give one camera per step live. The current Kafka class is a publisher; it is not a consumer. `BasicJsonCommunication` replays files offline for the `sync_*` scripts.
- **Aggregators** take the subscriber and publisher and run `loop()`:
  - `core.py: Aggregator` (`--aggregator standard`) takes the latest skeleton per queue, filters it by `VALID_BOXES`, then runs spatial fusion (`fusion/spatial_fusion.py`, distance clustering + median) and temporal fusion (`fusion/temporal_fusion.py`, tracking + EMA/filters).
  - `physics_aggregator.py: DynamicAggregator` (COMETH, the default and production choice) does per-camera Hungarian association to `DynamicSkeleton` models, removes outliers and below-floor points, then runs convex IK on a biomechanical model (`COMETH/BODY12.xml`, `bsm.osim`) using 12 of the 18 joints. It does not output the neck.
- `filter/` holds the FLK, Butterworth, Savitzky-Golay and tracker filters (`--enable-filter`). `skeleton/skeleton.py` is the 18-joint `Skeleton`. `util/constant.py` holds the message keys, `Joints` and the per-topic `VALID_BOXES`. `util/GlobalOption.py` holds every threshold and the axis convention.
- **New aggregator, `bevibe_agg/` + `bevibe_aggregator.py`** (`ISTRUCTIONS.md` §8.1). It is independent of the old code and needs only numpy and scipy. It reads the same INI, plus an optional `[BEVIBE]` section: `input-suffix` (replaces `ENABLE_PATCH_FOR_ICE`), `source`, `min-conf`, and `assoc.*`/`fusion.*`/`track.*` parameters, which `--set` can override. It runs on message timestamps, so offline (`python -m bevibe_agg.offline`) and live runs give identical output.
  - Flow: `inputs.py` decodes the old-format, `smplx` and `meta` topics into per-camera frames. `aggregator.py` runs association, track creation and merging. `fusion.py` holds the multi-view fusion methods; the default `ray` uses the camera positions from `meta`. `tracker.py` holds the per-joint filters.
  - Optional SMPL-X output (`smplx-model` in `[BEVIBE]`, off by default): `smplx_fit.py` runs the edge node's closed-form IK (`bevibe_agg/smplx/`, a copy of `mqtt_maeve_cpp/bevibe_edge/smplx_ik.py` to keep in sync) on each track and adds a `smplx` field per person in `con`, or publishes it on `smplx-topic`. `SMPLX_NEUTRAL.npz` is licensed: load it from the NAS (`HUMAN_MODEL/SMPL_MODELS/`), never commit it.
  - The SMPL-X solver has three implementations that must stay in sync and agree to 1e-12 (`bench/check_ik_batch.py`): `smplx/ik.py` (reference, identical to the edge node's since `mqtt_maeve_cpp` 34e9fb8), `ik_batch.py` (vectorized numpy), and `ik_numba.py` (compiled, the default when numba is installed: optional, see `requirements-bevibe.txt`).
  - Live, `bevibe_aggregator.py` runs three processes, decoder → aggregator → output, with catch-up when late (`processes=auto`: one process when fewer than 2 CPUs are available, as in the 1-CPU ICE pod). Offline (`Pipeline.feed`) runs the same stages in sequence, so outputs are identical. Live only, `clock.py` realigns cameras whose clock is off by more than 25 ms (synchronised cameras are untouched).
  - Production image: `Dockerfile.bevibe` (`befine-aggregator:v9`, drop-in for v6: same ConfigMap, only the tag changes). The ICE target copies `SMPLX_NEUTRAL.npz`, `body_prior.npz` and `hand_prior.npz` from a separate `--build-context smplx=<dir>` (never from the repo), then loads `deploy/bevibe-ice.ini` as `/opt/bevibe/defaults.ini` through `BEVIBE_DEFAULTS`. The ConfigMap's `[BEVIBE]` overrides these defaults. Test it as the cluster runs it with `IMAGE=<image> AGGREGATOR=bevibe bench/run.sh ...` (1 CPU, 2000 MiB). `replay.py --skew befine/<cam>/=<ms>` simulates an edge node with its clock off.
  - `bevibe_agg/body/` implements `fusion.method=body`: constrained skeleton fit, AMASS pose prior, Kalman filter and hand-pose prediction. `bevibe_agg.body.prior` provides `convert`, `train`, `hands-convert` and `hands-train`; source sequences are under `~/nas/dataset/AMASS` (SMPL-X neutral, stage II). The derived `.npz` files and converted AMASS data are research-only and must never be committed.
  - `bench/stress.py <bench> K` builds a K-times-replicated bench to test with many people.
  - Run it live with `AGGREGATOR=bevibe bench/run.sh ...`. Compare configurations offline with `.venv/bin/python bench/sweep.py 'label:fusion.method=median,...'` or `--grid methods|panoptic` (`--bench vicon 'panoptic*'` = every bench; `smplx=1` also scores the SMPL-X joints).
- `tool/from_3d_to_25d.py` imports successfully. The bench still uses the 2023 copy from commit `117e047` so the production 2.5D conversion stays unchanged.

## Known pitfalls and fixes (verified 2026-12-23, details in `ISTRUCTIONS.md` §4)

- MQTT live timestamp retrieval is implemented: latest message per camera, as v6. COMETH (`origin/main`) and standard publish live on the benches (`ISTRUCTIONS.md` §6.4). The standard path on this code has many more ID switches than the 2023 version (not investigated yet).
- The live default is Z-up. Set `[GENERAL] height-axis=1` and `arrow-up=-1` for Panoptic Y-down offline runs. `sync_*_aggregator.py` defaults to those Panoptic values and accepts overrides.
- `[SUBSCRIBE-COMMUNICATION] topic-suffix` controls MQTT input topics. Empty means the configured topic as-is; `/3d` bypasses the 2.5D republisher. The old `ENABLE_PATCH_FOR_ICE` constant remains only as a backwards-compatible fallback.
- COMETH `origin/main` removed its root `__init__.py` re-export and changed model setup. The aggregator imports `COMETH.COMETH` when needed, keeps the BODY15 XML order, and seeds `skeleton_from_nimble` before fitting. Pinned dependencies worked in live bench runs.
- COMETH branch `fix-qpik` (with aggregator branch `cometh-fix`) replaces cvxpy in `qpIK` with a fixed-size QP compiled by numba (`COMETH/COMETH/qp_solver.py`, about 3 s of compilation at start-up) and drops the Kalman filter, which had no effect. It keeps up with 7 people; without numba it does not. Do not turn on numba's disk cache there: it breaks when COMETH is imported both as `COMETH` and as `COMETH.COMETH`. Numbers in `ISTRUCTIONS.md` §6.4.
- The standard path pads 16-joint inputs to 18 with NaNs before fusion and uses 18×3 empty arrays. Kafka output remains 18 joints.
- COMETH association discounts errors along the camera rays, so it needs camera positions: from the retained `<topic>/meta` messages, else `KNOWN_CAMERA_POSITIONS`. Pass the `*_meta.json` files to live benches (`bench/panoptic_all.sh` does). New one-camera models are published only with a plausible pose. Details in `ISTRUCTIONS.md` §6.7.
- COMETH branch `pose-prior` (aggregator branch `cometh-prior`) adds `mapIK`, which weighs cameras, previous pose and an AMASS pose prior by their uncertainty. It is off unless `[GENERAL] cometh-prior=<npz>` is set (`PRIOR=<npz>` for `bench/run.sh`). The prior comes from `COMETH/utils/train_pose_prior.py`, lives in `~/.cache/cometh/`, and is research-only: never commit it. Details in `ISTRUCTIONS.md` §6.10.
- COMETH branch `rays` (aggregator branch `cometh-rgb`) adds `--aggregator cometh-rgb` (`ray_aggregator.py`): calibrated RGB cameras only, 2D points on `<topic>/2d`, no depth. It needs the pose prior, `extrinsics` and `camera.K` in the meta messages, and at least two cameras on a person, unless `[GENERAL] cometh-single=true` (`SINGLE=1` for `bench/run.sh`): then one camera is enough, from the feet on the floor and the apparent size of the limbs, so the floor must be at z = 0. 2D recordings come from `bench/make_points2d.py`. Run it with `PRIOR=<npz> AGGREGATOR=cometh-rgb bench/panoptic_all.sh <label> yolo26s_2d`. Details in `ISTRUCTIONS.md` §6.11.
- `bench/paper/` compares COMETH with other methods (RPT, MVPose, Pose2Sim, OpenPTrack, Kwon, Cotton, Faster-VoxelPose) on Panoptic, H36M, Shelf and OpenCap for a paper (branch `paper-bench`, COMETH branch `paper`). Choose parameters on its `dev_*` scenes only, never on the test scenes. The proposed method is the second version of `mapIK` (`mapik2`); `--offline` also writes `mapik2-offline` (`COMETH/COMETH/smoother.py`, for recordings: it uses later frames), an alternative and not the main proposal. The first version (`mapik`) is at commits `2de6964` and COMETH `204c6e9`. `calibration.py` fits the uncertainty of the keypoints on the dev scenes (`calibration.json`, `keypoint_error()` in COMETH) and measures its coverage. `guard.py` is a virtual robot that also counts the people a method misses (`guard.json`, fitted on dev and frozen), `entrances.py` measures how late people who enter are found. `--single` (label `mapik3`) is `mapik2` that also places the people that only one camera sees: from 1 to N cameras with the same engine. Results, ablation and limits in `ISTRUCTIONS.md` §6.12.
- `VALID_BOXES` and `KNOWN_CAMERA_POSITIONS` are still hard-coded for `befine/jetsonzed0X` topics. Other names (such as bench `befine/nx4`) skip the box check.
- The publisher password is read with `[1:-1]` (it strips quotes), so it must be quoted in the INI.

## Rules

- Never write passwords or tokens into files, commits, memories or messages. `ice-configuration` holds plaintext credentials: never quote them.
- Production changes (manifests, image tags, Jetson configs) and system changes on parco06 or the Jetsons need the user's explicit OK first.
- The SMPL-X model is licensed for research only. Never publish it outside the university's private registries.
- Several people work on `master`, so use branches and PRs.
