"""command_link.py -- drive commands -> the ESP32, and every rule about when they may be sent. No ROS, no port.

THE CONVERSATION (all frames 64 bytes; the ESP32 answers each one with a status frame):
    INSTALL  "I am your new controller"      -> Installed
    ARM      "unlock motor and steering"     -> Applied, armed
    SET      steering + acceleration         -> Applied          one per drive command
    REVOKE   "motor neutral, steering off"   -> Revoked, disarmed

    IDLE -- arm() --> INSTALLING --> ARMING --> ARMED --> STOPPING --> IDLE

THE RULES
  1. Only arm() arms: a person's request. Never at start-up, after a reconnect or after a restart of the ESP32.
     Refused unless the car stands still and a drive command is arriving that does not ask to accelerate.
  2. No drive command for 150 ms -> STOPPING: brake, steering held; REVOKE when the car stands still. Not REVOKE at
     once: the car would roll on with the steering loose. Commands that come back are ignored until a new arm().
     In between the last command is repeated every 30 ms: otherwise the ESP32's own 100 ms would end first.
     Why 150: when the MPC is silent the supervisor needs 100 ms to decide and then sends the backup's command.
  3. Answers missing for 80 ms, the ESP32 restarted / disarmed / timed out, no wheel speed, port lost -> SILENCE.
     The ESP32 (profile 12) stops by itself after 100 ms without commands: brake, or neutral if it is blind too.
  4. NaN / inf is never sent and does not count as a command. Too big a value is limited to the ESP32's range.
  5. Acceleration 0 is not a stop: the ESP32 holds its speed.
  6. The intent number is always 0: with it a negative acceleration can never select reverse.

Threads: the reading thread calls message(), wheel(), tick(); ROS calls the others. One lock around everything.
"""
import collections
import math
import struct
import threading
import time

from apex_esp_bridge import frames as fr

INSTALL, ARM, SET, REVOKE = 1, 2, 3, 5
IDLE, INSTALLING, ARMING, ARMED, STOPPING = 'idle', 'installing', 'arming', 'armed', 'stopping'

PROFILES = (12,)                                  # firmware with the command timeout and the output frame (0x15)
STEER_MAX = struct.unpack('<f', struct.pack('<f', 0.33161256))[0]      # rad = 19 deg
ACCEL_MIN, ACCEL_MAX = -3.0, 3.0                  # m/s^2

COMMAND_S = 0.15                                  # rule 2
ANSWER_S = 0.08                                   # rule 3
WHEEL_S = 0.15                                    # rule 3: the wheel speed comes every 10 ms
STATUS_S = 0.35                                   # status and diagnostic come every 100 ms
ARM_ANSWER_S = 0.20
STILL_MPS, STILL_S = 0.05, 0.5                    # "stands still"
BRAKE_PERIOD_S = 0.02
REPEAT_S = 0.03                                   # rule 2
STOP_MAX_S = 5.0                                  # still not standing: leave it to the ESP32's own timeout

_COMMAND = struct.Struct('<B3x6I2Q2f6x')
SOURCES = {'mpc': 'NOMINAL', 'backup': 'BACKUP', 'brake': 'SUPERVISOR', 'zero': 'SUPERVISOR'}


def command_frame(action, boot, seq, session, now_us, steering=0.0, accel=0.0):
    """boot .. session: whose command this is. The id is the sequence number, epoch 1, intent 0 (rule 6)."""
    return fr.make_frame(fr.COMMAND, 1, _COMMAND.pack(action, boot, seq, session, 1, seq, 0,
                                                      now_us, now_us + 100_000, steering, accel))


class CommandLink:

    def __init__(self, log=lambda level, text: None, clock=time.monotonic):
        self.log = log
        self.clock = clock
        self.lock = threading.RLock()
        self.state = IDLE
        self.why = 'not armed yet'                # why it is not armed (for the log and /diagnostics)
        self.count = collections.Counter()
        self.sent = collections.OrderedDict()     # number of a SET -> stamp of its drive command
        self.drivers = collections.OrderedDict()  # stamp of a drive command -> whose it is
        self.port_lost('not connected')

    # ------------------------------------------------------------------------------------------------ the port
    def port_open(self, write):
        with self.lock:
            self.port_lost('not armed yet')
            self.write = write

    def port_lost(self, why='USB connection lost'):
        with self.lock:
            self._silence(why)
            self.write = None
            self.status = self.diag = None
            self.status_t = self.diag_t = self.wheel_t = self.command_t = -math.inf
            self.still_since = None
            self.speed = self.command = None      # command: (steering, accel, stamp_ns)
            self.waiting = collections.deque()    # (number, time) of commands without an answer

    # ----------------------------------------------------------------------------------- what the ESP32 says
    def message(self, m, now):
        with self.lock:
            if isinstance(m, fr.Diagnostic):
                self.diag, self.diag_t = m, now
            elif isinstance(m, fr.Output):
                if self.state in (ARMED, STOPPING) and m.boot == self.boot and m.flags & fr.OUT_TIMED_OUT:
                    self._silence('the ESP32 got no valid command in time and stopped by itself')
            elif isinstance(m, fr.Status):
                self.status, self.status_t = m, now
                if self.state != IDLE:
                    self._answer(m, now)

    def _answer(self, m, now):
        if m.boot != self.boot:
            return self._silence('the ESP32 restarted')
        while self.waiting and (m.seq - self.waiting[0][0]) % 2 ** 32 < 2 ** 31:
            self.waiting.popleft()
        mine = m.session == self.session and m.response == self.seq
        code = fr.CODES[m.code] if m.code < len(fr.CODES) else f'code {m.code}'
        if self.state == INSTALLING:
            if m.response == self.seq:
                if code != 'Installed' or m.session != self.session:
                    return self._silence(f'the ESP32 refused the connection: {code}')
                self._go(ARMING, now)
                self._send(ARM, now)
        elif self.state == ARMING:
            if mine:
                if code != 'Applied' or not m.flags & fr.ST_ARMED:
                    return self._silence(f'the ESP32 refused to arm: {code}')
                self._go(ARMED, now)
                self.log('warn', 'ARMED: drive commands now reach the motor and the steering')
                self._set(now)
        elif not m.flags & fr.ST_ARMED:
            self._silence(f'the ESP32 disarmed itself ({code})')
        elif mine and code != 'Applied':          # it does not count for the ESP32's timeout: rule 3 follows
            self.count[f'refused by the ESP32: {code}'] += 1
            if self.count[f'refused by the ESP32: {code}'] % 100 == 1:
                self.log('warn', f'the ESP32 refused a command: {code}')

    def wheel(self, speed, now):
        with self.lock:
            if abs(speed) >= STILL_MPS:
                self.still_since = None
            elif self.still_since is None or now - self.wheel_t > WHEEL_S:
                self.still_since = now
            self.wheel_t, self.speed = now, speed

    # ------------------------------------------------------------------------------------------ what we ask for
    def drive(self, steering, accel, stamp_ns, now):
        """One drive command (rad, + left; m/s^2)."""
        with self.lock:
            if not (math.isfinite(steering) and math.isfinite(accel)):
                self.count['drive command not finite'] += 1
                if self.count['drive command not finite'] % 100 == 1:
                    self.log('error', 'a drive command is NaN or infinite: not sent')
                return
            s = min(max(steering, -STEER_MAX), STEER_MAX)
            a = min(max(accel, ACCEL_MIN), ACCEL_MAX)
            if s != steering and abs(steering) - STEER_MAX > 1e-6 or a != accel:
                self.count['drive command limited'] += 1
                if self.count['drive command limited'] % 100 == 1:
                    self.log('warn', f'drive command limited: steering {steering:.3f} -> {s:.3f} rad, '
                                     f'acceleration {accel:.2f} -> {a:.2f} m/s2')
            self.command, self.command_t = (s, a, stamp_ns), now
            if self.state == ARMED:
                self._set(now)

    def driver(self, stamp_ns, name):
        """From /supervisor/selection: whose command the one with this stamp is."""
        with self.lock:
            self.drivers[stamp_ns] = name
            while len(self.drivers) > 200:
                self.drivers.popitem(last=False)

    def source(self, m, stamp_ns):
        """The command in an output frame -> (source, its stamp) for native_latch."""
        with self.lock:
            stamp = None if m.flags & fr.OUT_TIMED_OUT or m.boot != self.boot else self.sent.get(m.held_id)
            name = SOURCES.get(self.drivers.get(stamp))
            if name is None or not 0 <= stamp <= stamp_ns:
                return 'EXTERNAL', None           # our own brake, the ESP32's own stop, or not known (yet)
            return name, stamp

    def arm_refusal(self, now):
        """Why arming is not allowed now; None = allowed."""
        st, dg = self.status, self.diag
        if self.write is None or st is None or now - self.status_t > STATUS_S:
            return 'the ESP32 is not connected'
        if dg is None or now - self.diag_t > STATUS_S or dg.boot != st.boot:
            return 'no diagnostic from the ESP32 yet'
        if dg.profile not in PROFILES:
            return f'firmware profile {dg.profile} is not allowed (needed: {", ".join(map(str, PROFILES))})'
        if self.state != IDLE:
            return f'already {self.state}'
        if st.flags & fr.ST_ARMED:
            return 'the ESP32 is still armed from before: wait until it has stopped by itself'
        if not st.flags & fr.ST_PWM_ENABLED:
            return 'the ESP32 cannot write its outputs: restart it'
        if dg.intent:
            return 'the ESP32 was used by another program (intent is not 0): restart it'
        if now - self.wheel_t > WHEEL_S:
            return 'no wheel speed'
        if self.still_since is None or now - self.still_since < STILL_S:
            return 'the car is moving'
        if now - self.command_t > COMMAND_S:
            return 'no drive command is arriving (is the supervisor running?)'
        if self.command[1] > 0:
            return 'the drive command already asks to accelerate'
        return None

    def arm(self, now):
        """Starts arming -> None, or why not. armed() tells how it ended."""
        with self.lock:
            why = self.arm_refusal(now)
            if why is None:
                self.boot, self.seq = self.status.boot, self.status.seq
                self.session = self.status.session % 0xFFFFFFFF + 1
                self.waiting.clear()
                self.sent.clear()
                self._go(INSTALLING, now)
                self._send(INSTALL, now)
            return why

    def armed(self):
        """How arm() ended: None = not decided yet, else (armed?, text)"""
        with self.lock:
            if self.state in (INSTALLING, ARMING):
                return None
            return (True, 'armed') if self.state == ARMED else (False, self.why)

    def ready(self, m, now):
        """For /embedded/actuator_status: would the ESP32 obey a drive command now? m: its newest output frame"""
        with self.lock:
            dg = self.diag
            return (self.state == ARMED and m.boot == self.boot and now - self.wheel_t <= WHEEL_S
                    and m.flags & (fr.OUT_ARMED | fr.OUT_WRITTEN | fr.OUT_TIMED_OUT) == fr.OUT_ARMED | fr.OUT_WRITTEN
                    and m.fault in fr.HARMLESS_FAULTS
                    and dg is not None and now - self.diag_t <= STATUS_S and bool(dg.flags & fr.DG_WHEEL_FRESH))

    def expiry_ready(self, now):
        """Is the ESP32's own command timeout there? Known from the firmware's number, not tested."""
        with self.lock:
            return self.diag is not None and now - self.diag_t <= STATUS_S and self.diag.profile in PROFILES

    def disarm(self, now, why='disarmed on request'):
        with self.lock:
            if self.state == ARMED:
                self._stop(why, now)
            elif self.state in (INSTALLING, ARMING):
                self._revoke(why, now)
            return self.state

    def close(self, now):
        """The program ends: nobody is left to watch the braking, so the ESP32's own timeout finishes it."""
        with self.lock:
            if self.state == IDLE:
                return
            if self._still(now) or self.state in (INSTALLING, ARMING):
                self._revoke('the bridge was closed', now)
            else:
                self._brake(now)
                self._silence('the bridge was closed')

    # ------------------------------------------------------------------------------------------------ the clock
    def tick(self, now):
        """After every read of the port, at least 50 times a second. now = the time of that read: an answer that is
        still waiting in the port is not missing."""
        with self.lock:
            if self.state == IDLE:
                return
            if self.waiting and now - self.waiting[0][1] > (ANSWER_S if self.state in (ARMED, STOPPING)
                                                            else ARM_ANSWER_S):
                return self._silence('the ESP32 does not answer')
            if self.state in (INSTALLING, ARMING):
                if now - self.since > 2 * ARM_ANSWER_S:
                    self._revoke('arming took too long', now)
                return
            if now - self.wheel_t > WHEEL_S:
                return self._silence('no wheel speed')
            if self.state == ARMED:
                if now - self.command_t > COMMAND_S:
                    self._stop('no drive command for 150 ms', now)
                elif now - self.sent_t >= REPEAT_S:
                    self._set(now)
            elif self._still(now):
                self._revoke(self.why, now)
            elif now - self.since > STOP_MAX_S:
                self._silence(f'{self.why}; not standing after {STOP_MAX_S:.0f} s')
            elif now - self.brake_t >= BRAKE_PERIOD_S:
                self._brake(now)

    # ------------------------------------------------------------------------------------------------- helpers
    def _still(self, now):
        return self.still_since is not None and now - self.wheel_t <= WHEEL_S and now - self.still_since >= STILL_S

    def _go(self, state, now):
        self.state, self.since = state, now

    def _silence(self, why):
        """Send nothing more: the ESP32 stops by itself."""
        if self.state != IDLE:
            self.log('error', f'NOT ARMED any more: {why}. The ESP32 stops the car by itself; a new arm is needed')
        self.state, self.why = IDLE, why

    def _stop(self, why, now):
        self.log('error', f'STOPPING: {why}. Braking, then disarmed; a new arm is needed')
        self.why = why
        self._go(STOPPING, now)
        self._brake(now)

    def _brake(self, now):
        self.brake_t = now
        self._send(SET, now, self.last_steering, ACCEL_MIN)

    def _revoke(self, why, now):
        self._send(REVOKE, now)
        if self.state != IDLE:
            self.log('warn', f'disarmed: {why}')
        self.state, self.why = IDLE, why

    def _set(self, now):
        steering, accel, stamp = self.command
        if self._send(SET, now, steering, accel):
            self.sent[self.seq] = stamp
            while len(self.sent) > 200:
                self.sent.popitem(last=False)

    last_steering = 0.0
    boot = None

    def _send(self, action, now, steering=0.0, accel=0.0):
        self.seq = (self.seq + 1) % 2 ** 32 or 1
        try:
            self.write(command_frame(action, self.boot, self.seq, self.session, self.status.now_us, steering, accel))
        except OSError as e:                      # the reading thread notices a pulled cable too
            self._silence(f'cannot write to the port: {e}')
            return False
        now = self.clock()                        # not the caller's: a busy Pi may be late already
        self.last_steering, self.sent_t = steering, now
        self.waiting.append((self.seq, now))
        return True
