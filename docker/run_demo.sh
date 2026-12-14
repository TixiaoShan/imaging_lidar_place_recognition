#!/bin/bash
# Headless evaluation: plays a registered bag (points_raw + LIO-SAM path) through the
# place-recognition node and scores every reported loop closure (docker/loop_eval.py).
set -eo pipefail
# shellcheck disable=SC1091
source /catkin_ws/devel/setup.bash

PKG=/catkin_ws/src/imaging_lidar_place_recognition
BAG=${BAG:-/data/indoor_registered.bag}
RATE=${RATE:-3.0}          # README plays the bags with -r 3
TP_RADIUS=${TP_RADIUS:-2.0}
MIN_PRECISION=${MIN_PRECISION:-0.95}
IMAGE_CROP=${IMAGE_CROP:-256}
NUM_THREADS=${NUM_THREADS:-3}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
export OUT_DIR
export ROS_HOME="$OUT_DIR/ros_home"   # writable whatever the container uid

if [ ! -f "$BAG" ]; then
    echo "[demo] bag not found: $BAG (download with docker/fetch_indoor.sh, mount it at /data)"
    echo "[demo] RESULT: FAIL"
    exit 1
fi

# Upstream params with the image crop / thread count overridden (upstream file untouched).
CONFIG="$OUT_DIR/params.yaml"
sed -e "s/^image_crop:.*/image_crop: ${IMAGE_CROP}/" \
    -e "s/^num_threads:.*/num_threads: ${NUM_THREADS}/" \
    "$PKG/config/params.yaml" > "$CONFIG"

PIDS=()
cleanup() {
    for p in "${PIDS[@]}"; do kill -INT "$p" 2>/dev/null || true; done
    wait 2>/dev/null || true
}
trap cleanup EXIT

roscore -p "${ROS_MASTER_PORT:-11311}" > "$OUT_DIR/roscore.log" 2>&1 &
PIDS+=($!)
ROSCORE=$!
until rostopic list > /dev/null 2>&1; do
    kill -0 "$ROSCORE" 2>/dev/null || { cat "$OUT_DIR/roscore.log"; echo "[demo] RESULT: FAIL"; exit 1; }
    sleep 0.5
done

rosparam set /lio_loop_config_file "$CONFIG"
stdbuf -oL -eL rosrun imaging_lidar_place_recognition imaging_lidar_place_recognition_main \
    > "$OUT_DIR/node.log" 2>&1 &
NODE=$!
PIDS+=("$NODE")
python -u "$PKG/docker/loop_eval.py" _tp_radius:="$TP_RADIUS" _out_dir:="$OUT_DIR" \
    _min_precision:="$MIN_PRECISION" &
EVAL=$!
# publishers are advertised once the DBoW3 vocabulary is loaded
until rostopic list 2>/dev/null | grep -q "^/loop_detector/time$"; do
    kill -0 "$NODE" 2>/dev/null || { cat "$OUT_DIR/node.log"; echo "[demo] RESULT: FAIL"; exit 1; }
    sleep 0.5
done
echo "[demo] node ready (vocabulary loaded); playing $BAG at ${RATE}x, results in $OUT_DIR"

START=$(date +%s)
rosbag play -q -d 2 -r "$RATE" "$BAG" --topics /points_raw /lio_sam/mapping/path
sleep 5
echo "[demo] bag finished after $(( $(date +%s) - START )) s"

kill -INT "$EVAL"
wait "$EVAL"
grep -q "RESULT: PASS" "$OUT_DIR/summary.txt"
