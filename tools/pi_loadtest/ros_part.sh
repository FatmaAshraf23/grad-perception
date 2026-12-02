#!/usr/bin/env bash
# ros_part.sh <bag> <out> [parts] [play_seconds] -- the ROS side of the Pi load test. Runs INSIDE the apex-humble
# container (run_loadtest.sh starts it).
#   LIVE (Pi clock):  the car launch's LiDAR stage (rplidar_node + scan_deskew + sensor_frames) in ROS DOMAIN 1, so
#                     its /scan_a1 never mixes with the replayed /scan_a1; the camera's detection_bridge.
#   REPLAYED:         load_replay.launch.py + restamp_play.py (the recording on the Pi's own clock, stamps shifted
#                     to "now") of /scan_a1 /imu/data /vehicle/measured, <parts> times. The replay nodes restart
#                     between plays: the recording begins again at the start pose with the car standing still.
#   play_seconds > 0 stops each play early (smoke test).
set -u
BAG="$1"; OUT="$2"; PARTS="${3:-2}"; PLAY_S="${4:-0}"; LIDAR="${LIDAR:-1}"     # LIDAR=0: no live A1M8
set +u; source /opt/ros/humble/setup.bash; source "$HOME/ros2_ws/install/setup.bash"; set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 RCUTILS_LOGGING_BUFFERED_STREAM=0 RCUTILS_COLORIZED_OUTPUT=0 PYTHONDONTWRITEBYTECODE=1
L="$HOME/loadtest"; mkdir -p "$OUT"
say() { echo "$(date +%T) $*"; }
with_ctrlc() {   # call ONLY with &. A script's `cmd &` IGNORES Ctrl+C (SIGINT) -- the camera ignored our stop in
                # smoke 1. This resets SIGINT to normal, then BECOMES the command (exec), so $! is its pid.
    exec python3 -c 'import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}
start() { local n="$1"; shift; with_ctrlc "$@" > "$OUT/$n.log" 2>&1 & echo $! > "$OUT/$n.pid"; say "started $n (pid $!)"; }
stop() {     # like Ctrl+C; harder only if it does not stop within 30 s
    local pid; pid="$(cat "$OUT/$1.pid" 2>/dev/null)" || return 0
    kill -0 "$pid" 2>/dev/null || return 0
    kill -INT "$pid"
    for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || { say "stopped $1"; return 0; }; sleep 0.5; done
    say "$1 did not stop within 30 s -> TERM/KILL"; kill -TERM "$pid" 2>/dev/null; sleep 2; kill -KILL "$pid" 2>/dev/null
    return 0
}
exe() { echo "$(ros2 pkg prefix "$1")/lib/$1/$2"; }     # the program itself: `ros2 run` does not pass Ctrl+C on
cleanup() { stop play; stop tfrep; stop replay; stop bridge; stop lidar; }
trap 'say "stop requested"; cleanup; exit 0' INT TERM

say "bag $BAG, parts $PARTS, play limit ${PLAY_S} s (0 = whole bag), live LiDAR $LIDAR"
if [ "$LIDAR" = 1 ]; then start lidar env ROS_DOMAIN_ID=1 ros2 launch apex_bringup car.launch.py localization:=false
else say "live LiDAR OFF (control run)"; fi
start bridge "$(exe camera_publisher detection_bridge)" --ros-args \
    -p camera_info_file:="$HOME/ros2_ws/src/tools/camera_calibration/results/calibration_1640x1232_pi.yaml"
for p in $(seq 1 "$PARTS"); do
    say "=== part $p of $PARTS"
    start replay ros2 launch "$L/load_replay.launch.py"
    start tfrep python3 "$L/tf_static_repeater.py" 0.275
    for _ in $(seq 60); do grep -q 'amcl ACTIVE' "$OUT/replay.log" && break; sleep 1; done
    grep -h -o 'load_replay: .*\|WARNING load_replay: .*' "$OUT/replay.log" | head -1
    say "activation: $(grep -h -o '[a-z_]* ACTIVE after [0-9.]* s' "$OUT/replay.log" | tr '\n' ';')"
    sleep 3
    start play python3 "$L/restamp_play.py" "$BAG" --seconds "$PLAY_S" /scan_a1 /imu/data /vehicle/measured
    while kill -0 "$(cat "$OUT/play.pid")" 2>/dev/null; do sleep 2; done
    say "play $p finished"
    sleep 3
    stop tfrep; stop replay
    cp "$OUT/replay.log" "$OUT/replay_part$p.log"; cp "$OUT/play.log" "$OUT/play_part$p.log"
done
cleanup
say "ROS part done"
