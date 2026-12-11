# CMU Panoptic bench: `170407_office2`, HD frames 2050-3850 (60 s), Kinects 6-10

The data files are not in git (do not commit or push them): on parco06 they are in this folder, elsewhere
regenerate them with the commands below.

1 person (id 0) in an office scene. No old-node files: the 2024 trt_pose outputs of this sequence are only per-frame files inside the sequence folder, not converted.

Same world, clock, file formats and adapter as `bench/panoptic` (`170407_haggling_a1`): see
`bench/panoptic/data/README.md`. Files: `gt.json.gz`, `kN_new.json.gz`, `kN_smplx.json.gz`, `kN_meta.json`. No `kN_old` (see above).

Regenerate (parco06 GPU, ~3-6 min per Kinect from the NAS), from `/home/emartini/mqtt_maeve_cpp`:

```bash
SEQ=~/nas/dataset/panoptic-toolbox/170407_office2
for n in 6 7 8 9 10; do
  python tool/record.py --frames $SEQ --panoptic-kinect $n --hd-range 2050 3850 \
      --smplx-model <SMPLX_NEUTRAL.npz> --models-dir <models> --preset lightweight \
      --out k${n}_new.json --out-smplx k${n}_smplx.json --out-meta k${n}_meta.json
  python tool/panoptic.py calib --seq $SEQ --kinect $n --out-e E_k$n.txt --out-k K_k$n.txt   # -> ../cfg
done
python tool/panoptic.py gt --seq $SEQ --hd 2050 3850 --out gt.json
gzip -9 *.json   # except the meta files
```
