#!/bin/bash
# The methods of the literature on a scene: bench/paper/run_others.sh <processes> <"net net ..."> <cameras,cameras> <scene> ...
# LIMIT=1800 gives up on a run after 1800 s. Results that exist are not computed again. Environments: see the header of each file of methods/.
cd "$(dirname "$0")/../.." || exit 1
P=$1; NETS=$2; CAMS=$3; shift 3
E=~/.cache/paper
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
have() { [ -e "bench/paper/results/$1/$2.npz" ]; }
for s in "$@"; do for c in ${CAMS//,/ }; do for n in $NETS; do
    if [ -e bench/paper/data/$s/${n}_2d.npz ]; then
        have $s rpt__${n}__2d__$c || echo "$E/rpt/.venv/bin/python bench/paper/methods/rpt.py $s --net $n --kind 2d --cameras $c"
        have $s mvpose__${n}__2d__$c || echo "$E/mvpose/.venv/bin/python bench/paper/methods/mvpose.py $s --net $n --kind 2d --cameras $c"
        have $s pose2sim__${n}__2d__$c || echo "$E/pose2sim/bin/python bench/paper/methods/pose2sim.py $s --net $n --kind 2d --cameras $c"
    fi
    if [ -e bench/paper/data/$s/${n}_3d.npz ]; then
        have $s openptrack__${n}__3d__$c || echo ".venv/bin/python bench/paper/methods/openptrack.py $s --net $n --kind 3d --cameras $c"
    fi
done; done; done | xargs -P $P -I{} bash -c 'timeout ${LIMIT:-0} {} 2>&1 | grep -v "^ *$" | tail -1'
