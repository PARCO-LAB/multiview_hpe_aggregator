# CMU Panoptic bench: `170407_haggling_a1`, HD frames 3400-5200 (60 s), Kinects 6-10

The data files are not in git (do not commit or push them): on parco06 they are in this folder, elsewhere
regenerate them with the commands below.

Multi-person bench: 3 people, then 2 of them leave, then 3 new people enter (ground truth ids 0-2 then 3-5). Source
on the NAS: `~/nas/dataset/panoptic-toolbox/170407_haggling_a1` (Kinect v2 colour 1920x1080 + depth, 30 Hz).

World: metres, **Z up, floor at z = 0** (Panoptic `(x, z, -y) / 100`), like the Vicon bench and the ICE cluster, so
the aggregator needs the same settings on both benches. Clock: Panoptic `univ_time` in ms (shared by the Kinects and
the ground truth; not epoch).

| File | Content |
|---|---|
| `gt.json.gz` | ground truth: JSON list of `{"timestamp", "hd", "people": [{"id", "keypoints": 18 x [x,y,z] or []}]}` (LEGACY_PARTS order, from `hdPose3d_stage1_coco19`, i.e. triangulated OpenPose joints, not markers) |
| `kN_new.json.gz` | new edge node (2026-12-11), old format (`continuousState`), topic `befine/kN/3d` |
| `kN_smplx.json.gz` | new edge node, `befine/kN/3d/smplx` frame messages (format v1), same run as `kN_new` |
| `kN_meta.json` | new edge node, `befine/kN/3d/meta` |
| `kN_old.json.gz` | old trt_pose node (2024 run, `panoptic-toolbox/trtpose3D/<seq>.N.json`), converted to this world, 30 Hz on the HD frames |

The `kN_*` files are what `bench/run.sh panoptic` replays; `.gz` is read directly by `replay.py` and
`mqtt_maeve_cpp/tool/eval_multi.py`.

Regenerate (parco06 GPU, ~4 min per Kinect from the NAS), from `/home/emartini/mqtt_maeve_cpp`:

```bash
SEQ=~/nas/dataset/panoptic-toolbox/170407_haggling_a1
for n in 6 7 8 9 10; do
  python tool/record.py --frames $SEQ --panoptic-kinect $n --hd-range 3400 5200 \
      --smplx-model <SMPLX_NEUTRAL.npz> --models-dir <models> --preset lightweight \
      --out k${n}_new.json --out-smplx k${n}_smplx.json --out-meta k${n}_meta.json
  python tool/panoptic.py old --seq $SEQ --kinect $n --hd 3400 5200 --out k${n}_old.json
  python tool/panoptic.py calib --seq $SEQ --kinect $n --out-e E_k$n.txt --out-k K_k$n.txt   # -> ../cfg
done
python tool/panoptic.py gt --seq $SEQ --hd 3400 5200 --out gt.json
gzip -9 *.json   # except the meta files
```

The adapter (`mqtt_maeve_cpp/tool/panoptic.py`) registers the Kinect depth to the colour image simply (nearest depth
frame in time, no colour undistortion): the input is not perfect, but it is the same for every aggregator tested.
