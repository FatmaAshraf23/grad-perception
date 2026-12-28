"""latch.py -- what the ESP32 reports -> the texts of /embedded/native_latch and /embedded/actuator_status. No ROS.

native_latch = "the ESP32 is using this command now".

WHO READS IT: the safety supervisor and the MPC (schema apex.embedded.native-latch/1, JSON in a std_msgs/String). They
must know which steering and acceleration are really in use, not which ones were sent.

WHERE IT COMES FROM: the ESP32's output frame (0x15), sent right after it has written the two PWM outputs. These are
the command values in use, NOT a measurement: nobody measures where the servo really is.

WHEN NOTHING IS PUBLISHED (a wrong confirmation is worse than none; the supervisor stops the car when it is silent):
  - disarmed: the servo gets no pulses, so no steering angle is held
  - the ESP32 could not write its outputs
source: NOMINAL (MPC), BACKUP or SUPERVISOR = whose drive command it is, with that command's stamp (command_link.py).
EXTERNAL without a stamp = nobody's: just armed, the bridge's or the ESP32's own brake, or not known.
"""
import json

from apex_esp_bridge import frames as fr

SCHEMA, STATUS_SCHEMA = 'apex.embedded.native-latch/1', 'apex.embedded.actuator-status/1'
VALID_NS = 80_000_000                             # the reports come every 10 ms; the ESP32 itself stops after 100 ms
STATUS_VALID_NS = 150_000_000                     # the vehicle profile allows at most 200 ms


def native_latch(stamp_ns, m, producer, source='EXTERNAL', selection_stamp_ns=None):
    """stamp_ns: ROS time of the PWM write; m: frames.Output -> text, or None if nothing is confirmed."""
    if not m.flags & fr.OUT_ARMED or not m.flags & fr.OUT_WRITTEN:
        return None
    return json.dumps({
        'schema': SCHEMA, 'producer': producer, 'clock': 'ros',
        'epoch': f'{m.boot:08x}',                 # new at every start of the ESP32
        'sequence': m.report,                     # +1 per PWM write: a lost frame is seen as a gap
        'stamp_ns': stamp_ns, 'valid_until_ns': stamp_ns + VALID_NS,
        'source': source, 'selection_stamp_ns': selection_stamp_ns,
        'delta_rad': m.steering, 'a_cmd_mps2': m.accel,
        'confirmed_latched': True})


def actuator_status(stamp_ns, producer, profile_sha256, ready, estop_clear, expiry_ready):
    """"May the car start?" for the supervisor's launch. Every answer must be exactly true, or it refuses.
    ready: armed, outputs written, wheel speed there, no fault. expiry_ready: the ESP32 stops by itself without commands.
    estop_clear: nobody measures an emergency stop yet -> false, unless assume_estop_clear says to pretend."""
    return json.dumps({
        'schema': STATUS_SCHEMA, 'producer': producer, 'clock': 'ros', 'profile_sha256': profile_sha256,
        'stamp_ns': stamp_ns, 'valid_until_ns': stamp_ns + STATUS_VALID_NS,
        'ready': bool(ready), 'estop_clear': bool(estop_clear), 'expiry_ready': bool(expiry_ready)})
