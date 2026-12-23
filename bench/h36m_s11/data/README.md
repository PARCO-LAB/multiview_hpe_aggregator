# Human3.6M bench, subject S11: 4 RGB cameras, CPN + Ray3D, Vicon

The data files are not in git (do not commit or push them: the dataset licence forbids it). Regenerate them with
`bench/make_h36m.py` (command and choices in its header; needs the NAS, about 1 minute, no GPU).

- **What differs from the Vicon and Panoptic benches:** no depth sensor, other cameras, another 2D estimator (CPN) and a
  learned monocular lifter (Ray3D). The error is along the viewing ray and changes slowly, it is not depth-sensor noise.
- **Content:** 4 excerpts of 10 s (seconds 5-15 of each action), 2 s apart, 25 Hz, one person id per excerpt.
- **Files:** `c<camera>_new.json.gz` (old edge-node format), `c<camera>_meta.json` (extrinsics, K), `gt.json.gz` (50 Hz,
  12 limb joints, no neck). Same formats as `bench/panoptic`.
- **Limits:** Ray3D was trained on Human3.6M (other subjects, same cameras and joint definition), so the input is better
  than on unseen scenes. Which 2D detections and training run produced `3D_Ray3D_4` is not documented on the NAS.
