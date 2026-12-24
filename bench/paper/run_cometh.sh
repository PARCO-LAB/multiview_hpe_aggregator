#!/bin/bash
# COMETH on a scene: bench/paper/run_cometh.sh <processes> <"net net ..."> <cameras,cameras> <scene> ...
# METHODS="mapik qpik mean", KINDS="2d 3d" and EXTRA="--off network" can be set. Results that exist are not computed again.
cd "$(dirname "$0")/../.." || exit 1
P=$1; NETS=$2; CAMS=$3; shift 3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in "$@"; do for m in ${METHODS:-mapik qpik mean}; do for k in ${KINDS:-2d 3d}; do for n in $NETS; do
    [ -e bench/paper/data/$s/${n}_$k.npz ] && echo "$s --method $m --kind $k --net $n --cameras $CAMS --missing${EXTRA:+ $EXTRA}"
done; done; done; done | xargs -P "$P" -L1 .venv/bin/python bench/paper/methods/cometh.py 2>&1 | grep -a --line-buffered "ms/tick\|Error"
