# Shelf bench: 5 RGB cameras, Multi-HMR, up to 4 people around a shelf

The data files are not in git (do not commit or push them: Multi-HMR and SMPL-X are research-only). Regenerate them with
`bench/make_shelf.py` (command and choices in its header; needs the NAS and about 1.5 GB of GPU memory, ~8 minutes).

- **What differs from the Vicon and Panoptic benches:** no depth sensor, other cameras, a one-stage estimator that outputs
  SMPL-X joints. Hidden joints are always filled in, and the distance is guessed from one image (up to 20 cm of bias per
  camera, constant in time). People stand close together, behind each other and behind the shelf.
- **Content:** frames 290-600 and 2350-3199 at 25 fps, 48 s in all, with a 2 s pause and new person ids in between.
- **Files:** `s<camera>_new.json.gz` (old edge-node format), `s<camera>_meta.json` (extrinsics, K), `gt.json.gz` (12 limb
  joints annotated by hand). Same formats as `bench/panoptic`.
- **Limits:** the ground truth does not annotate everyone in every frame, so DetPr and MOTA only make sense as
  comparisons between methods (the single cameras give DetPr 39-44%). The annotations are a few cm accurate.
