# CMU Panoptic bench: `160422_ultimatum1`, HD frames 11573-13373 (60 s), Kinects 6-10

The data files are not in git (do not commit or push them): on parco06 they are in this folder, elsewhere
regenerate them with the commands below.

7 people all the time (ground truth ids 20-26), a group game standing close together: crowded, many occlusions. The window with the most people of the sequence.

Same world, clock, file formats and adapter as `bench/panoptic` (`170407_haggling_a1`): see
`bench/panoptic/data/README.md`. Files: `gt.json.gz`, `kN_new.json.gz`, `kN_smplx.json.gz`, `kN_meta.json`, `kN_old.json.gz` (2024 trt_pose node).

Regenerate (parco06 GPU, ~3-6 min per Kinect from the NAS), from `/home/emartini/mqtt_maeve_cpp`:

```bash
SEQ=~/nas/dataset/panoptic-toolbox/160422_ultimatum1
for n in 6 7 8 9 10; do
  python tool/record.py --frames $SEQ --panoptic-kinect $n --hd-range 11573 13373 \
      --smplx-model <SMPLX_NEUTRAL.npz> --models-dir <models> --preset lightweight \
      --out k${n}_new.json --out-smplx k${n}_smplx.json --out-meta k${n}_meta.json
  python tool/panoptic.py old --seq $SEQ --kinect $n --hd 11573 13373 --out k${n}_old.json
  python tool/panoptic.py calib --seq $SEQ --kinect $n --out-e E_k$n.txt --out-k K_k$n.txt   # -> ../cfg
done
python tool/panoptic.py gt --seq $SEQ --hd 11573 13373 --out gt.json
gzip -9 *.json   # except the meta files
```
