#!/bin/bash
# Aggregator bench: replays per-camera edge-node recordings through the 2.5D republisher and the aggregator of this
# repo, like the ICE cluster does, and records the aggregator output.
#
#   bench/run.sh <bench> <label> <cam1.json> ... <camN.json> [topic=file ...]
#
# <bench> is a folder of bench/ (vicon, panoptic) with cfg/cameras (camera names, one per line, in the order of the
# files), cfg/aggregator.ini (subscribes befine/<camera>), cfg/E_<camera>.txt and cfg/K_<camera>.txt (republisher).
# The camera files are old-format recordings, published on befine/<camera>/3d. Extra topic=file pairs are passed to
# replay.py as they are, e.g. the SMPL-X streams of format=both (see <bench>/data/README.md):
#   befine/nx4/3d/smplx=bench/vicon/data/nx4_s0_lift_smplx.json befine/nx4/3d/meta=bench/vicon/data/nx4_meta.json ...
# Both live benches use a world in metres with Z up and the floor at z = 0. The generated INI sets height-axis=2 and
# arrow-up=1 when supported; the sed below keeps older revisions working too.
#
# Env: REV=<git rev> runs that commit (default: the working tree, uncommitted changes included); production
#        befine-aggregator:v6 = REV=346fd94 RAW3D=1.
#      RAW3D=1 sets topic-suffix=/3d in the generated INI when supported, and patches ENABLE_PATCH_FOR_ICE in older
#        revisions: the aggregator reads raw edge output and bypasses the 2.5D republisher. RAW3D=0 reads <topic>,
#        i.e. the republisher output.
#      CONVERT=true|false 2.5D conversion in the republisher (default true), only matters with RAW3D=0.
#      AGGREGATOR=bevibe runs the new aggregator (bevibe_aggregator.py, AGG_ARGS e.g. "--set fusion.method=median");
#      AGGREGATOR=cometh-rgb runs COMETH on the 2D recordings (<cam>_<net>_2d of make_points2d.py, topic <topic>/2d); it
#        needs PRIOR and the meta files.
#      AGGREGATOR=cometh|standard (default: the revision's own default, cometh since 2024 as in production; the 2023
#        code, REV=117e047, has no --aggregator flag and no ENABLE_PATCH_FOR_ICE: run it with RAW3D=0 and
#        CONVERT=false to skip the 2.5D), AGG_ARGS=extra multip_aggregator args.
#      PRIOR=<npz> sets cometh-prior: COMETH uses mapIK with that prior on the poses (absolute path).
#      SINGLE=1 sets cometh-single: with AGGREGATOR=cometh-rgb, also the people that only one camera sees.
#      IMAGE=<docker image> runs a published aggregator image instead (its own flag value applies); with
#        AGGREGATOR=bevibe, an image of Dockerfile.bevibe, started as on the cluster (own CMD, 1 CPU, 2000 MiB).
# Output: bench/out/<bench>/<label>_agg.jsonl (+ logs). Score it with mqtt_maeve_cpp/tool/eval_aggregator.py (Vicon,
# one person) or mqtt_maeve_cpp/tool/eval_multi.py (Panoptic, several people).
set -euo pipefail
B=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$B/.." && pwd)
PY=$REPO/.venv/bin/python
PORT=18831
BENCH=$1; LABEL=$2; shift 2
CFG=$B/$BENCH/cfg
mapfile -t CAMS < "$CFG/cameras"
[ $# -ge ${#CAMS[@]} ] || { echo "need ${#CAMS[@]} recordings (${CAMS[*]})" >&2; exit 2; }
OUT=$B/out/$BENCH
mkdir -p "$OUT"
AGG_INI=$OUT/${LABEL}_aggregator.ini
cp "$CFG/aggregator.ini" "$AGG_INI"
TOPIC_SUFFIX=$([ "${RAW3D:-0}" = 1 ] && printf '/3d' || true)
POINTS=3d
if [ "${AGGREGATOR:-}" = cometh-rgb ]; then POINTS=2d; TOPIC_SUFFIX=/2d; fi
if grep -q '^topic-suffix=' "$AGG_INI"; then
    sed -i "s|^topic-suffix=.*|topic-suffix=$TOPIC_SUFFIX|" "$AGG_INI"
else
    sed -i "/^\[SUBSCRIBE-COMMUNICATION\]/a topic-suffix=$TOPIC_SUFFIX" "$AGG_INI"
fi
if grep -q '^height-axis=' "$AGG_INI"; then
    sed -i -e 's/^height-axis=.*/height-axis=2/' -e 's/^arrow-up=.*/arrow-up=1/' "$AGG_INI"
else
    sed -i "/^\[GENERAL\]/a height-axis=2\narrow-up=1" "$AGG_INI"
fi
sed -i '/^cometh-prior=/d' "$AGG_INI"
[ -z "${PRIOR:-}" ] || sed -i "/^\[GENERAL\]/a cometh-prior=$PRIOR" "$AGG_INI"
sed -i '/^cometh-single=/d' "$AGG_INI"
[ -z "${SINGLE:-}" ] || sed -i "/^\[GENERAL\]/a cometh-single=true" "$AGG_INI"
docker rm -f bench-mqtt bench-agg >/dev/null 2>&1 || true
docker run -d --rm --name bench-mqtt --network host -v "$B/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" \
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
REP=$B/out/republisher-2023
[ -d "$REP" ] || { mkdir -p "$REP" && git -C "$REPO" archive 117e047 | tar -x -C "$REP"; }
for cam in "${CAMS[@]}"; do
    cat > "$OUT/republisher_$cam.ini" <<EOF
[SUBSCRIBE-COMMUNICATION]
communicator=mqtt
broker-ip=127.0.0.1
port=$PORT
topic=befine/$cam/3d
clientid=republisher-$cam-sub
username=
password=
qos=0
auth=false

[PUBLISH-COMMUNICATION]
communicator=mqtt
broker-ip=127.0.0.1
port=$PORT
topic=befine/$cam
clientid=republisher-$cam-pub
username=
password=
qos=0
auth=false

[GENERAL]
convert=${CONVERT:-true}
debug=false
EOF
    (cd "$REP" && exec "$PY" tool/from_3d_to_25d.py -c "$OUT/republisher_$cam.ini" \
        --extrinsic "$CFG/E_$cam.txt" --intrinsic "$CFG/K_$cam.txt" -l ERROR) > "$OUT/${LABEL}_rep_$cam.log" 2>&1 &
    PIDS+=($!)
done
if [ -z "${IMAGE:-}" ]; then
    # run from a copy so that REV/RAW3D never touch the working tree
    AGG=$OUT/agg-$LABEL
    rm -rf "$AGG" && mkdir -p "$AGG"
    if [ -n "${REV:-}" ]; then git -C "$REPO" archive "$REV" | tar -x -C "$AGG"
    else rsync -a --exclude .git --exclude .venv --exclude bench --exclude COMETH --exclude COMETH_HANDOFF.md "$REPO/" "$AGG/"; fi
    ln -s "$REPO/COMETH" "$AGG/COMETH"
    sed -i "s/^ENABLE_PATCH_FOR_ICE = .*/ENABLE_PATCH_FOR_ICE = $([ "${RAW3D:-0}" = 1 ] && echo True || echo False)/" \
        "$AGG/communication/mqtt_communication.py"
    if [ -f "$AGG/util/GlobalOption.py" ]; then
        sed -i -e 's/^ARROW_UP = .*/ARROW_UP = 1/' -e 's/^HEIGHT_AXIS = .*/HEIGHT_AXIS = 2/' "$AGG/util/GlobalOption.py"
    fi
    if [ "${AGGREGATOR:-}" = bevibe ]; then
        # new aggregator (bevibe_agg): reads <topic>/3d (+ /smplx, /meta) itself, RAW3D/CONVERT do not apply.
        # Compile the numba SMPL-X solver first (cached: ~30 s the first time for this copy, then 0.1 s), so the
        # aggregator does not miss the start of the replay.
        (cd "$AGG" && "$PY" -m bevibe_agg.smplx.ik_numba) > "$OUT/${LABEL}_numba.log" 2>&1 || true
        (cd "$AGG" && exec "$PY" bevibe_aggregator.py --config "$AGG_INI" --log INFO ${AGG_ARGS:-}) \
            > "$OUT/${LABEL}_aggregator.log" 2>&1 &
    else
        (cd "$AGG" && exec "$PY" multip_aggregator.py --config "$AGG_INI" --subscriber mqtt --log ERROR \
            ${AGGREGATOR:+--aggregator "$AGGREGATOR"} ${AGG_ARGS:-}) > "$OUT/${LABEL}_aggregator.log" 2>&1 &
    fi
    PIDS+=($!)
elif [ "${AGGREGATOR:-}" = bevibe ]; then
    # new aggregator image (Dockerfile.bevibe): started like the ICE cluster does, i.e. with the image's own CMD, the
    # config on /mnt/nas/config.ini and the pod limits of 80_befine_aggregator.yml (1 CPU, 2000 MiB);
    # AGG_ARGS (e.g. "--set smplx-model=/opt/smplx/SMPLX_NEUTRAL.npz") are appended to that CMD
    docker run -d --rm --name bench-agg --network host --cpus 1 --memory 2000m \
        -v "$AGG_INI:/mnt/nas/config.ini:ro" "$IMAGE" \
        ${AGG_ARGS:+python3 bevibe_aggregator.py --config /mnt/nas/config.ini --log INFO $AGG_ARGS} >/dev/null
else
    docker run -d --rm --name bench-agg --network host -v "$AGG_INI:/mnt/nas/config.ini:ro" "$IMAGE" \
        python3 multip_aggregator.py --config /mnt/nas/config.ini --subscriber mqtt --log ERROR ${AGG_ARGS:-} >/dev/null
fi
sleep 15   # torch + nimblephysics import
PAIRS=()
for i in "${!CAMS[@]}"; do PAIRS+=("befine/${CAMS[$i]}/$POINTS=$1"); shift; done
"$PY" "$B/replay.py" --port $PORT --out "$OUT/${LABEL}_agg.jsonl" "${PAIRS[@]}" "$@"
