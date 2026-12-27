#!/usr/bin/env bash
# esp.sh -- the ESP32 (IMU + wheel speed) on the car, one short command per step. The motor battery is NOT needed:
# the ESP32 is powered by the Pi's USB. It prints the real command behind every step (lines starting with "+").
#
#   bash ~/calib/esp.sh install            copy the bridge (~/calib/esp/apex_esp_bridge) to ~/esp_ws and build it
#   bash ~/calib/esp.sh check              is the ESP32 plugged in? which port, which USB chip (changes nothing)
#   bash ~/calib/esp.sh start [AXES]       start the bridge (container apex-esp), recording to ~/ros2_ws/calib/esp/
#                                          AXES = the IMU axes for the car's front, left, up (default "x y z")
#   bash ~/calib/esp.sh view [seconds]     what the IMU and the wheel say, in words (default 8 s)
#   bash ~/calib/esp.sh log                the bridge's last lines
#   bash ~/calib/esp.sh again              restart the bridge only: the ESP32's boot number must NOT change
#   bash ~/calib/esp.sh axes [file] [--drive M --turn DEG]   how the IMU is mounted, from a recording (default: newest)
#   bash ~/calib/esp.sh stop               stop the bridge
set -u
C=apex-esp; K="$HOME/calib"; W="$HOME/ros2_ws"; E="$HOME/esp_ws"; D="$W/calib/esp"; ID=/home/dev/ros2_ws/calib/esp
ENVS='source /opt/ros/humble/setup.bash; source ~/ros2_ws/install/setup.bash; source ~/esp_ws/install/setup.bash; export PYTHONUNBUFFERED=1 RCUTILS_COLORIZED_OUTPUT=0'
mkdir -p "$D" "$E/src"
say()  { echo "+ $*"; }
die()  { echo "STOP: $*"; exit 1; }
up()   { docker ps --format '{{.Names}}' | grep -qx "$C"; }
# /dev from the host + permission for USB serial ports (ttyACM 166, ttyUSB 188): a pulled and re-plugged cable works
OPTS=(--init --rm --net=host -v /dev:/dev --device-cgroup-rule='c 166:* rmw' --device-cgroup-rule='c 188:* rmw'
      --group-add dialout -v "$W:/home/dev/ros2_ws" -v "$E:/home/dev/esp_ws")
RUN=(docker run "${OPTS[@]}" apex-humble)                       # a short-lived container (build, tests, analysis)
START=(docker run -d --name "$C" "${OPTS[@]}" apex-humble)      # the bridge, in the background
in_c() { say "(in the container) $1"; docker exec "$C" bash -c "$ENVS; $1"; }
newest() { ls -1t "$D"/*.raw 2>/dev/null | head -1; }

cmd="${1:-help}"; [ $# -gt 0 ] && shift
case "$cmd" in
install)
    [ -d "$K/esp/apex_esp_bridge" ] || die "$K/esp/apex_esp_bridge is missing (copy it from the laptop first)"
    say "rm -rf ~/esp_ws/src/apex_esp_bridge; cp -r ~/calib/esp/apex_esp_bridge ~/esp_ws/src/"
    rm -rf "$E/src/apex_esp_bridge" && cp -r "$K/esp/apex_esp_bridge" "$E/src/" || die copy
    say "(new container) colcon build --packages-select apex_esp_bridge"
    "${RUN[@]}" bash -c 'source /opt/ros/humble/setup.bash; cd ~/esp_ws && colcon build --packages-select apex_esp_bridge 2>&1 | tail -3' || die build
    say "(new container) python3 test/test_esp_bridge.py"
    "${RUN[@]}" bash -c 'cd ~/esp_ws/src/apex_esp_bridge && python3 test/test_esp_bridge.py 2>&1 | tail -1';;
check)
    echo "ESP32 by name: $(ls /dev/serial/by-id/ 2>/dev/null | grep -i 1a86 || echo 'NOT FOUND (USB cable? the port marked COM?)')"
    echo "serial ports: $(ls /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | tr '\n' ' ')"
    dmesg 2>/dev/null | grep -iE 'ch343|cdc_acm|1a86' | tail -3
    echo "bridge running: $(up && echo yes || echo no)";;
start)
    up && die "already running (stop it: bash ~/calib/esp.sh stop)"
    docker ps --format '{{.Names}}' | grep -qx apex-ros && die "run_ros.sh's container is open -- leave it with 'exit' first"
    axes="${1:-x y z}"; f="$ID/esp_$(date +%Y%m%d_%H%M%S).raw"
    X="exec ros2 run apex_esp_bridge esp_bridge --ros-args -p imu_axes:='$axes' -p record:=$f"
    say "docker run ... $X"
    "${START[@]}" bash -c "$ENVS; $X > $ID/bridge.log 2>&1" > /dev/null || die "docker could not start"
    sleep 5; cut -c1-220 "$D/bridge.log" | grep -vE '^\s*$' | tail -6;;
view)
    up || die "the bridge is not running -- first: bash ~/calib/esp.sh start"
    in_c "timeout ${1:-8} ros2 run apex_esp_bridge esp_view";;
log)
    tail -n "${1:-15}" "$D/bridge.log" | cut -c1-250;;
again)
    up || die "the bridge is not running"
    b0=$(grep -oE 'boot number [0-9a-f]{8}' "$D/bridge.log" | tail -1)
    in_c "pkill -INT -f '[e]sp_bridge'"; sleep 2; up && docker stop -t 10 "$C" > /dev/null
    bash "$0" start "${1:-x y z}" > /dev/null; sleep 4
    b1=$(grep -oE 'boot number [0-9a-f]{8}' "$D/bridge.log" | tail -1)
    echo "before: ${b0:-?}  after: ${b1:-?}  -> $([ -n "$b0" ] && [ "$b0" = "$b1" ] && echo 'the ESP32 did NOT restart (good)' || echo 'the ESP32 RESTARTED when the port was opened')"
    grep -E 'ESP32 is running' "$D/bridge.log" | tail -1 | cut -c1-200;;
axes)
    f="${1:-}"; [ $# -gt 0 ] && shift
    [ -n "$f" ] || f="$(newest)"; [ -n "$f" ] || die "no recording in $D"
    f="$ID/$(basename "$f")"
    say "(new container) ros2 run apex_esp_bridge esp_axes $f $*"
    "${RUN[@]}" bash -c "$ENVS; ros2 run apex_esp_bridge esp_axes $f $*";;
stop)
    up || { echo "not running"; exit 0; }
    docker exec "$C" pkill -INT -f '[e]sp_bridge'; sleep 2; up && docker stop -t 10 "$C" > /dev/null
    echo "bridge stopped; recordings: $(ls -1 "$D"/*.raw 2>/dev/null | wc -l) in $D";;
*)  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//';;
esac
