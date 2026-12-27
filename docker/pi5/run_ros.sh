#!/usr/bin/env bash
# Start the Humble container. The LiDAR is passed in only if it is plugged in.
DEVICES=()
[ -e /dev/ttyUSB0 ] && DEVICES+=(--device /dev/ttyUSB0)
[ -e /dev/ttyACM0 ] && DEVICES+=(--device /dev/ttyACM0)   # ESP32
exec docker run -it --rm --net=host --name apex-ros \
  -v "$HOME/ros2_ws:/home/dev/ros2_ws" \
  -v "$HOME/.ros:/home/dev/.ros" \
  "${DEVICES[@]}" --group-add dialout apex-humble "$@"
