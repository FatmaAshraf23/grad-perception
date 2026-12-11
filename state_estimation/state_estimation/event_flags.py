#!/usr/bin/env python3
"""event_flags.py -- EVENT bits of /state_estimate that are HELD for a while (2026-12-09, supervisor request).
numpy-free, no ROS: unit-tested in test/test_event_flags.py.

WHY A HOLD
    Planning's safety supervisor (Ehab, request of 9 Dec) reads three EVENT bits in StateEstimate.flags:
    FLAG_CRASH (bit 12), FLAG_SPIN (bit 13), FLAG_STALL (bit 14). Any of them -> SAFE_STOP (it brakes, the car stays
    stopped until a person rearms it). An event such as a crash is a MOMENT, but /state_estimate is published at
    100-200 Hz and the supervisor runs at 50 Hz: a bit that is 1 in a single message could fall between two
    supervisor cycles. So after an event the bit stays 1 for at least hold_s (0.5 s, the supervisor's request).
    Longer is not needed: the supervisor latches the stop itself.

    EVENT bits are NOT health: they never change `mode` (mode = localization quality OK / DEGRADED / LOST).

HeldEvent -- one event bit
    trigger(t)  the event happened at time t (s, the SENSOR clock = the clock of the message stamps)
    active(t)   is the bit 1 in the message valid at time t? Called once per published message, in stamp order.

    RULE   The FIRST message after a trigger always carries the bit (even if its stamp is already past t + hold_s,
           e.g. a late confirmation), and the bit stays 1 up to and INCLUDING the first message whose stamp is
           >= (stamp of that first message) + hold_s. So the messages carrying it span >= hold_s of stamp time
           whatever the spacing of the stamps -- not "hold_s after the event, of which some may already be over".
           (Job 396: with "<= first + hold_s" alone, simulator stamps 9.4-10.6 ms apart gave 0.490 s twice: the
           message at +0.491 s was the last one inside, the next came at +0.501 s.)
           That one extra message is only carried if it follows the previous one within max_gap_s (normal message
           spacing); after a longer silence the hold simply ends (no stray bit long after the event).
           A new trigger while held extends the hold (never shortens it).
    CLOCK  If a message stamp lies more than back_s BEFORE the last trigger, the clock went back (simulator
           restart, a bag played in a loop): the hold is dropped instead of lasting until the old time comes again.
"""


class HeldEvent:
    def __init__(self, hold_s=0.5, back_s=1.0, max_gap_s=0.05):
        if not hold_s > 0.0:
            raise ValueError('HeldEvent needs hold_s > 0')
        self.hold_s, self.back_s, self.max_gap_s = float(hold_s), float(back_s), float(max_gap_s)
        self.until = None          # stamp (s) the hold must reach; None = not held
        self.last_on = None        # stamp of the last message that carried the bit
        self.pending = False       # triggered, but no message has carried the bit yet
        self.t_last = None         # time of the last trigger
        self.count = 0             # triggers so far (for the node's report)
        self.msgs = 0              # messages that carried the bit so far

    def trigger(self, t):
        t = float(t)
        self.count += 1
        self.t_last = t
        self.pending = True
        end = t + self.hold_s
        self.until = end if self.until is None else max(self.until, end)

    def active(self, t):
        if self.until is None:
            return False
        t = float(t)
        if self.t_last is not None and t < self.t_last - self.back_s:      # the clock went back
            self.clear()
            return False
        if self.pending:                                                     # first message after a trigger
            self.pending = False
            self.until = max(self.until, t + self.hold_s)
            return self._on(t)
        if t <= self.until:
            return self._on(t)
        if self.last_on is not None and self.last_on < self.until and t - self.last_on <= self.max_gap_s:
            return self._on(t)                                               # the first message at/after the end
        self.clear()                                                         # hold over
        return False

    def _on(self, t):
        self.last_on = t
        self.msgs += 1
        return True

    def clear(self):
        self.until, self.pending, self.last_on = None, False, None

    @property
    def held(self):
        return self.until is not None
