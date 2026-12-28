"""core.py -- bytes in, time-stamped samples out: everything the bridge does except ROS and the USB port. No ROS.

The node (bridge_node.py), the viewer (esp_view.py) and the tests all use this one class, so what is tested offline on a
recording is exactly what runs on the car.
"""
import collections

from apex_esp_bridge import frames as fr
from apex_esp_bridge.clock_map import ClockMap
from apex_esp_bridge.samples import ImuSample, Samples

CLOCK_ERROR_NS = 1_000_000                        # clock_map.py is better than this
CLOCK_BACK_NS = 500_000_000                       # stamps going back by more than this = somebody set the Pi's clock


class BridgeCore:

    def __init__(self, imu_axes='x y z', accept_unconfirmed=True):
        self.finder = fr.FrameFinder()
        self.samples = Samples(imu_axes, accept_unconfirmed)
        self.clock = ClockMap()
        self.count = collections.Counter()
        self.restarts = 0
        self.last = {}                            # kind of sample -> its last stamp
        self.control = []                         # of the last feed(): Status, Diagnostic, Output for command_link.py
        self.outputs = []                         # of the last feed(): [(stamp in ROS time [ns], frames.Output), ...]

    def link_lost(self):
        """The port was closed: half a frame may be left over, and nobody knows how long the pause lasts."""
        self.finder.buf.clear()
        self.clock.reset()

    def feed(self, chunk, raw_ns, ros_minus_raw_ns):
        """One read from the port + its arrival time -> [(stamp in ROS time [ns], ImuSample or WheelSample), ...]
        The commands the ESP32 is using (firmware profile 12) are in self.outputs afterwards."""
        out, self.outputs, self.control = [], [], []
        for frame in self.finder.feed(chunk):
            try:
                m = fr.decode(frame)
            except ValueError as e:
                self.count[str(e)] += 1
                continue
            if isinstance(m, (fr.Status, fr.Diagnostic, fr.Output)):
                self.control.append(m)
            if isinstance(m, fr.Output):
                self._output(m, raw_ns, ros_minus_raw_ns)
                continue
            pair = self.samples.feed(m)
            if self.samples.restarts != self.restarts:
                self.restarts = self.samples.restarts
                self.clock.reset()
            if pair is None:
                continue
            self.clock.add(pair.report_us, raw_ns * 1e-3)
            if not self.clock.ready:
                self.count['clock not matched yet'] += 1
                continue
            for s in sorted((s for s in (pair.imu, pair.wheel) if s is not None), key=lambda s: s.t_us):
                stamp = int(self.clock.to_pi_us(s.t_us) * 1e3) + ros_minus_raw_ns
                kind = 'imu' if isinstance(s, ImuSample) else 'wheel'
                last = self.last.get(kind)
                if last is not None and stamp <= last:
                    if last - stamp < CLOCK_BACK_NS:
                        self.count[f'{kind}: stamp not after the last one'] += 1
                        continue
                    self.count['the clock of the Pi was set back'] += 1
                self.last[kind] = stamp
                out.append((stamp, s))
        return out

    def _output(self, m, raw_ns, ros_minus_raw_ns):
        if m.boot != self.samples.boot or not self.clock.ready:
            self.count['output: clock not matched yet'] += 1    # after a restart: the old clock must not be used
            return
        stamp = int(self.clock.to_pi_us(m.written_us) * 1e3) + ros_minus_raw_ns
        arrival, last = raw_ns + ros_minus_raw_ns, self.last.get('output')
        # Two reports can be < 1 ms apart, closer than the clocks are known. A lost report makes the MPC forget its
        # history, so an error of that size is corrected, not refused.
        if arrival < stamp < arrival + CLOCK_ERROR_NS:
            stamp = arrival
        if last is not None and last - CLOCK_ERROR_NS < stamp <= last:
            stamp = last + 1000
        if stamp > arrival + CLOCK_ERROR_NS:
            self.count['output: time in the future'] += 1
        elif last is not None and last - CLOCK_BACK_NS < stamp <= last:
            self.count['output: stamp not after the last one'] += 1
        else:
            self.last['output'] = stamp
            self.outputs.append((stamp, m))

    def not_used(self):
        """Why samples or bytes were not used so far (for the log). Called from the report timer while the reading
        thread counts: dict() copies in one step (no Python code in between), only the copies are looped over."""
        c = collections.Counter(dict(self.count))
        c.update({k: v for k, v in dict(self.samples.count).items() if v})
        if self.finder.crc_errors:
            c['damaged frames'] = self.finder.crc_errors
        return c
