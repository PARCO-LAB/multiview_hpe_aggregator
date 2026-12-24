#!/bin/bash
# Ablation of mapik: bench/paper/run_ablation.sh <processes>. Results that exist are not computed again.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FIVE=k6+k7+k8+k9+k10; TWO=k6+k10
OPENCAP=$(for i in 2 3 4 5 7 8 9 10 11; do echo -n "opencap_s${i}_0 "; done)
for v in prior corr memory offsets robust limits conf cov depth; do
    e="--missing --off $v"          # conf only exists in 2D, cov and depth only in 3D
    [[ $v = cov || $v = depth ]] || {
        for s in office1 office2 haggling ultimatum; do echo "panoptic_$s --kind 2d --net vitpose,vitpose-occ --cameras $FIVE,$TWO $e"; done
        echo "$OPENCAP--kind 2d --net vitpose,vitpose-occ --cameras c1+c3 $e"
        echo "h36m_s11 --kind 2d --net vitpose --cameras c54138969+c55011271 $e"; }
    [ $v = conf ] || for s in office1 office2 haggling ultimatum; do echo "panoptic_$s --kind 3d --net vitpose,vitpose-occ --cameras $FIVE,$TWO $e"; done
done | xargs -P "$1" -L1 .venv/bin/python bench/paper/methods/cometh.py 2>&1 | grep -a --line-buffered "ms/tick\|Error"
