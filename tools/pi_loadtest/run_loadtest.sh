#!/usr/bin/env bash
# run_loadtest.sh <bag_name> [parts] [play_seconds] -- Pi 5 combined load test (stage 6 of the new-board plan).
# Starts, in this order: monitor.py (every 5 s: CPU per program, temperature, throttle, clock speed), the camera +
# YOLO 320 with 1 thread (host), the ROS container apex-load (ros_part.sh: live LiDAR + bridge + replayed
# localization/obstacles/fusion), Marwan's planner benchmark in a loop (host docker). Waits until the ROS part has
# played the bag <parts> times, then stops the rest and writes monitor/summary.txt.
# Output: ~/loadtest/out/run_<time>/ (~/loadtest/out/latest points to the newest). Stop early: ~/loadtest/stop_loadtest.sh
# Control runs: CAMERA=0, PLANNER=0 and/or LIDAR=0 in the environment leave that part out (default 1 = on).
# LIDAR=0: no live A1M8 (no /dev/ttyUSB0 needed); the replayed scans still feed the localization.
set -u
CAMERA="${CAMERA:-1}"; PLANNER="${PLANNER:-1}"; LIDAR="${LIDAR:-1}"
DEV=(); [ "$LIDAR" = 1 ] && DEV=(--device /dev/ttyUSB0 --group-add dialout)
BAGN="$1"; PARTS="${2:-2}"; PLAY_S="${3:-0}"
L="$HOME/loadtest"; TS="$(date +%Y%m%d_%H%M%S)"; OUT="$L/out/run_$TS"
mkdir -p "$OUT"; ln -sfn "$OUT" "$L/out/latest"
log() { echo "$(date +%T) $*" | tee -a "$OUT/run.log"; }
with_ctrlc() {   # call ONLY with &. A script's `cmd &` IGNORES Ctrl+C (SIGINT) -- the camera ignored our stop in
                # smoke 1. This resets SIGINT to normal, then BECOMES the command (exec), so $! is its pid.
    exec python3 -c 'import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}
running() { docker ps --format '{{.Names}}' | grep -qx apex-load; }
stop_pid() {     # stop_pid <pidfile> <name>: Ctrl+C, then TERM, then KILL (the camera ignored Ctrl+C in smoke 1)
    local pid; pid="$(cat "$1" 2>/dev/null)" || return 0
    for sig in INT TERM KILL; do
        kill -0 "$pid" 2>/dev/null || return 0
        kill -"$sig" "$pid" 2>/dev/null
        for _ in $(seq 20); do kill -0 "$pid" 2>/dev/null || { log "$2 stopped (SIG$sig)"; return 0; }; sleep 0.5; done
    done
    log "WARNING: $2 (pid $pid) is still running"
}
[ -d "$L/bags/$BAGN" ] || { log "STOP: no bag $L/bags/$BAGN"; exit 1; }
[ "$LIDAR" = 0 ] || [ -e /dev/ttyUSB0 ] || { log "STOP: LiDAR not plugged in (/dev/ttyUSB0 missing; LIDAR=0 runs without it)"; exit 1; }
docker ps --format '{{.Names}}' | grep -qx -e apex-load -e apex-ros && { log "STOP: a ROS container is already running"; exit 1; }
pgrep -f '[c]am_detect.py' > /dev/null && { log "STOP: cam_detect.py is already running (pids $(pgrep -f '[c]am_detect.py' | tr '\n' ' '))"; exit 1; }
log "start: bag $BAGN, parts $PARTS, play limit ${PLAY_S} s, camera $CAMERA, planner $PLANNER, live LiDAR $LIDAR; $(vcgencmd get_throttled) $(vcgencmd measure_temp)"
python3 "$L/monitor.py" --out "$OUT/monitor" --period 5 > "$OUT/monitor.log" 2>&1 &
echo $! > "$OUT/monitor.pid"
sleep 16                                   # 3 quiet samples first = idle baseline
if [ "$CAMERA" = 1 ]; then
    with_ctrlc "$HOME/camenv/bin/python" "$HOME/ros2_ws/src/pi_camera/cam_detect.py" --source picamera2:820x616:30 \
        --detector "onnx:$HOME/models/best_320.onnx:320:1" --exposure-us 4000 --gain 4 > "$OUT/cam_detect.log" 2>&1 &
    echo $! > "$OUT/cam.pid"; log "camera + YOLO 320 (1 thread) started"
else
    log "camera OFF (control run)"
fi
if docker run -d --init --rm --name apex-load --net=host "${DEV[@]}" -e LIDAR="$LIDAR" \
        -v "$HOME/ros2_ws:/home/dev/ros2_ws" -v "$L:/home/dev/loadtest" -v "$L/ros_home:/home/dev/.ros" \
        apex-humble bash -c "exec bash /home/dev/loadtest/ros_part.sh /home/dev/loadtest/bags/$BAGN /home/dev/loadtest/out/run_$TS/ros $PARTS $PLAY_S > /home/dev/loadtest/out/run_$TS/ros_part.log 2>&1" > /dev/null; then
    log "ROS container apex-load started"
else
    log "STOP: docker run failed"; stop_pid "$OUT/cam.pid" camera; kill -TERM "$(cat "$OUT/monitor.pid")"; exit 1
fi
[ "$PLANNER" = 1 ] && (
    cd "$HOME/pi_planning" || exit 1
    while docker ps --format '{{.Names}}' | grep -qx apex-load; do
        echo "=== run.sh start $(date +%T)"; ./run.sh; echo "=== exit $? $(date +%T)"   # 1 repetition = 3 windows, ~2 min
    done
) > "$OUT/planner_loop.log" 2>&1 &
[ "$PLANNER" = 1 ] && { echo $! > "$OUT/planner.pid"; log "planner loop started"; } || log "planner OFF (control run)"
while running; do sleep 10; done
log "ROS part finished"
stop_pid "$OUT/cam.pid" camera
for _ in $(seq 240); do kill -0 "$(cat "$OUT/planner.pid")" 2>/dev/null || break; sleep 1; done   # current run finishes
sleep 16                                   # quiet samples after
kill -TERM "$(cat "$OUT/monitor.pid")" 2>/dev/null; sleep 2
python3 "$L/monitor.py" --summary "$OUT/monitor" > /dev/null
log "end: $(vcgencmd get_throttled) $(vcgencmd measure_temp)"
log "DONE -> $OUT"
