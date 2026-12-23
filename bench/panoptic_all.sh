#!/bin/bash
# Runs one aggregator configuration on every CMU Panoptic bench (bench/panoptic*/, one per sequence) with bench/run.sh
# and scores it with mqtt_maeve_cpp/tool/eval_multi.py.
#
#   [REV=... RAW3D=... CONVERT=... AGGREGATOR=... AGG_ARGS=... IMAGE=...] bench/panoptic_all.sh <label> [new|old|<network>] [smplx]
#
# new (default) replays the new edge node recordings kN_new, old the 2024 trt_pose outputs kN_old (where the sequence
# has them), <network> those of bench/make_estimators.py (yolo26s, vitpose, multihmr); smplx also publishes the kN_smplx streams (format=both, new only). The kN_meta messages are always published. The env is passed to run.sh.
# BENCHES="panoptic panoptic_161029_build1" limits the sequences. Output per bench: bench/out/<bench>/<label>_agg.jsonl
# and <label>_eval.json; at the end one table with a row per sequence.
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$B/.." && pwd)
PY=$REPO/.venv/bin/python
EVAL=$(cd "$REPO/../mqtt_maeve_cpp/tool" && pwd)/eval_multi.py
LABEL=$1; SRC=${2:-new}; SMPLX=${3:-}
[ -z "$SMPLX" ] || [ "$SRC" = new ] || { echo "smplx needs new" >&2; exit 2; }
if [ -z "${BENCHES:-}" ]; then
    BENCHES=$(cd "$B" && for d in panoptic panoptic_*; do [ -f "$d/cfg/cameras" ] && echo -n "$d "; done; true)
fi
for bench in $BENCHES; do
    D=$B/$bench/data
    rm -f "$B/out/$bench/${LABEL}_eval.json"
    mapfile -t CAMS < "$B/$bench/cfg/cameras"
    FILES=(); EXTRA=()
    for cam in "${CAMS[@]}"; do
        FILES+=("$D/${cam}_$SRC.json.gz")
        EXTRA+=("befine/$cam/3d/meta=$D/${cam}_meta.json")   # camera positions
        [ -z "$SMPLX" ] || EXTRA+=("befine/$cam/3d/smplx=$D/${cam}_smplx.json.gz")
    done
    missing=0; for f in "${FILES[@]}"; do [ -f "$f" ] || missing=1; done
    if [ $missing = 1 ]; then echo "== $bench: no $SRC recordings, skipped"; continue; fi
    echo "== $bench"
    "$B/run.sh" "$bench" "$LABEL" "${FILES[@]}" "${EXTRA[@]}" > /dev/null
    "$PY" "$EVAL" --gt "$D/gt.json.gz" --aggregated "$LABEL=$B/out/$bench/${LABEL}_agg.jsonl" \
        --out "$B/out/$bench/${LABEL}_eval.json" | tail -n 1
done
echo
"$PY" - "$B" "$LABEL" $BENCHES <<'EOF'
import json, os, sys
b, label, benches = sys.argv[1], sys.argv[2], sys.argv[3:]
print('%-28s %6s %6s %5s %6s %9s %6s' % ('bench (' + label + ')', 'DetRe', 'DetPr', 'IDsw', 'MOTA', 'median_cm', 'pck10'))
for bench in benches:
    p = os.path.join(b, 'out', bench, label + '_eval.json')
    if os.path.exists(p):
        r = json.load(open(p))[0]
        print('%-28s %5.0f%% %5.0f%% %5d %5.0f%% %9.1f %5.0f%%' % (bench, 100 * r['det_recall'], 100 * r['det_precision'],
              r['id_switches'], 100 * r['mota'], r['median_cm'], 100 * r['pck10']))
EOF
