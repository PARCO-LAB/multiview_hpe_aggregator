#!/bin/bash
# Vicon bench: replays per-camera edge-node recordings through the 2.5D republisher and the aggregator of this repo,
# like the ICE cluster does, and records the aggregator output.
#
#   bench/vicon/run.sh <label> <nx4.json> <nx5.json> <nx6.json> [topic=file ...]
#
# The three files are old-format recordings, published on befine/nxN/3d. Extra topic=file pairs are passed to
# replay.py as they are, e.g. the SMPL-X streams of format=both (see data/README.md):
#   befine/nx4/3d/smplx=data/nx4_s0_lift_smplx.json befine/nx4/3d/meta=data/nx4_meta.json ...
#
# Env: REV=<git rev> runs that commit (default: the working tree, uncommitted changes included); production
#        befine-aggregator:v6 = REV=346fd94 RAW3D=1.
#      RAW3D=1 sets ENABLE_PATCH_FOR_ICE=True in communication/mqtt_communication.py, as in the production image:
#        the aggregator reads <topic>/3d (raw edge output) and the 2.5D republisher is bypassed. RAW3D=0 (default)
#        reads <topic>, i.e. the republisher output.
#      CONVERT=true|false 2.5D conversion in the republisher (default true), only matters with RAW3D=0.
#      AGGREGATOR=cometh|standard (default: the revision's own default, cometh since 2024 as in production; the 2023
#        code, REV=117e047, has no --aggregator flag and no ENABLE_PATCH_FOR_ICE: run it with RAW3D=0 and
#        CONVERT=false to skip the 2.5D), AGG_ARGS=extra multip_aggregator args.
#      IMAGE=<docker image> runs a published aggregator image instead (its own flag value applies).
# Output: bench/vicon/out/<label>_agg.jsonl (+ logs). Score it with mqtt_maeve_cpp/tool/eval_aggregator.py.
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$B/../.." && pwd)
PY=$REPO/.venv/bin/python
PORT=18831
LABEL=$1; shift
mkdir -p "$B/out"
OUT=$B/out
docker rm -f bench-mqtt bench-agg >/dev/null 2>&1 || true
docker run -d --rm --name bench-mqtt --network host -v "$B/cfg/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" \
    eclipse-mosquitto:2 >/dev/null
sleep 2
PIDS=()
cleanup() {
    kill "${PIDS[@]}" 2>/dev/null || true
    [ -n "${IMAGE:-}" ] && docker logs bench-agg > "$OUT/${LABEL}_aggregator.log" 2>&1
    docker rm -f bench-mqtt bench-agg >/dev/null 2>&1 || true
}
trap cleanup EXIT
# production republisher = image befine-edge:republisher-25d (2023); on master tool/from_3d_to_25d.py no longer
# imports (communication/ changed), so it runs from the 2023 tree
REP=$OUT/republisher-2023
[ -d "$REP" ] || { mkdir -p "$REP" && git -C "$REPO" archive 117e047 | tar -x -C "$REP"; }
for n in 4 5 6; do
    sed "s/^convert=.*/convert=${CONVERT:-true}/" "$B/cfg/republisher_nx$n.ini" > "$OUT/republisher_nx$n.ini"
    (cd "$REP" && exec "$PY" tool/from_3d_to_25d.py -c "$OUT/republisher_nx$n.ini" \
        --extrinsic "$B/cfg/E_nx$n.txt" --intrinsic "$B/cfg/K_nx$n.txt" -l ERROR) > "$OUT/${LABEL}_rep_nx$n.log" 2>&1 &
    PIDS+=($!)
done
if [ -z "${IMAGE:-}" ]; then
    # run from a copy so that REV/RAW3D never touch the working tree
    AGG=$OUT/agg-$LABEL
    rm -rf "$AGG" && mkdir -p "$AGG"
    if [ -n "${REV:-}" ]; then git -C "$REPO" archive "$REV" | tar -x -C "$AGG"
    else rsync -a --exclude .git --exclude .venv --exclude bench --exclude COMETH "$REPO/" "$AGG/"; fi
    ln -s "$REPO/COMETH" "$AGG/COMETH"
    sed -i "s/^ENABLE_PATCH_FOR_ICE = .*/ENABLE_PATCH_FOR_ICE = $([ "${RAW3D:-0}" = 1 ] && echo True || echo False)/" \
        "$AGG/communication/mqtt_communication.py"
    (cd "$AGG" && exec "$PY" multip_aggregator.py --config "$B/cfg/aggregator.ini" --subscriber mqtt --log ERROR \
        ${AGGREGATOR:+--aggregator "$AGGREGATOR"} ${AGG_ARGS:-}) > "$OUT/${LABEL}_aggregator.log" 2>&1 &
    PIDS+=($!)
else
    docker run -d --rm --name bench-agg --network host -v "$B/cfg/aggregator.ini:/mnt/nas/config.ini:ro" "$IMAGE" \
        python3 multip_aggregator.py --config /mnt/nas/config.ini --subscriber mqtt --log ERROR ${AGG_ARGS:-} >/dev/null
fi
sleep 15   # torch + nimblephysics import
"$PY" "$B/replay.py" --port $PORT --out "$OUT/${LABEL}_agg.jsonl" \
    befine/nx4/3d="$1" befine/nx5/3d="$2" befine/nx6/3d="$3" "${@:4}"
