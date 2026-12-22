"""clock_map.py -- the ESP32's clock -> the Pi's clock. No ROS.

WHY: every ROS message needs the time its sample was TAKEN, in the Pi's time. The ESP32 only knows the microseconds
since it started. For every pair we know both ends:
    report    ESP32 time when it was sent
    arrival   Pi time when its last byte was read
    arrival - report = (difference of the two clocks) + (how long it travelled)
The travel time jumps around (USB, a busy Pi: 0.3 ms typical, 3 ms sometimes, far more under load) but it can never be
shorter than the fastest trip. So the SMALLEST difference is the clean one:
    offset = min(arrival - report)
The two crystals do not run equally fast (8 Dec: the ESP32 31 ppm = 0.03 ms per second faster), so the offset must be
able to move: down at once (a faster trip was seen), up slowly by `creep_ppm` (5x the real drift, still only 0.15 ms/s).

The fastest trip itself also takes time; the part we know is subtracted: the two frames are 96 bytes = 1.04 ms on the
wire at 921600 baud. What is left (USB, < ~0.5 ms, i.e. < 3 mm at 5 m/s) cannot be seen from here.

Arrival times use the Pi's CLOCK_MONOTONIC_RAW, which nobody adjusts. chrony may slow down, speed up or (at the start)
move the ROS clock; that is added afterwards, so it cannot disturb this estimate.
"""

WIRE_US = (54 + 42) * 10 / 921600 * 1e6           # data + timing frame, 10 bits per byte


class ClockMap:

    def __init__(self, creep_ppm=150.0, warm_pairs=50):
        self.creep = creep_ppm * 1e-6
        self.warm_pairs = warm_pairs
        self.reset()

    def reset(self):
        """After a restart of the ESP32: its clock began at 0 again."""
        self.offset = None                        # us: arrival - report of the fastest trip
        self.last_report = None
        self.pairs = 0
        self.delay_us = 0.0                       # how much slower than the fastest trip the last pair was

    def add(self, report_us, arrival_us):
        d = arrival_us - report_us
        if self.offset is None:
            self.offset = d
        else:
            up = self.offset + self.creep * (report_us - self.last_report)
            self.offset = d if d < up else up
        self.last_report = report_us
        self.pairs += 1
        self.delay_us = d - self.offset

    @property
    def ready(self):
        """The first trips after opening the port can be slow ones: 50 pairs (0.5 s) before any time is trusted."""
        return self.pairs >= self.warm_pairs

    def to_pi_us(self, esp_us):
        """ESP32 time -> CLOCK_MONOTONIC_RAW of the Pi, microseconds."""
        return esp_us + self.offset - WIRE_US
