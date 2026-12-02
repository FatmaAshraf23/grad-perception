#!/usr/bin/env bash
# stop_loadtest.sh -- end a running load test early. Stops the ROS container; run_loadtest.sh then stops the camera,
# the planner loop and the monitor and writes the summary itself. With --hard (run_loadtest.sh is gone): stop all.
docker stop -t 60 apex-load > /dev/null 2>&1 && echo "ROS container apex-load stopped"
if [ "${1:-}" = "--hard" ]; then
    O="$HOME/loadtest/out/latest"
    for sig in INT TERM KILL; do pkill -"$sig" -f '[c]am_detect.py' && sleep 5; done; pgrep -f '[c]am_detect.py' > /dev/null || echo "camera stopped"
    kill "$(cat "$O/planner.pid" 2>/dev/null)" 2>/dev/null && echo "planner loop stopped"
    docker ps -q --filter ancestor=apex-pi-compute:v0 | xargs -r docker stop -t 10 > /dev/null && echo "planner container stopped"
    kill -TERM "$(cat "$O/monitor.pid" 2>/dev/null)" 2>/dev/null && echo "monitor stopped"
fi
