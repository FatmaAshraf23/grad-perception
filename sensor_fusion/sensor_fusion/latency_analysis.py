"""latency_analysis -- the maths of the camera latency test (latency_probe), without ROS so it can be tested.

The camera films a light that switches at known moments: flash_window.py's window (BLACK <-> WHITE on a screen) or the
Pi's green LED (pi_camera/led_probe.py). Every picture is reduced to a grid of cell brightnesses (GRID). For every
switch at time t (in the clock of the stamps):
  pre   = pictures STAMPED in (t - guard - 0.25 s, t - guard]: certainly taken before the switch;
  post  = pictures stamped in (t - guard, t + max_delay];
  guard = how much EARLIER than the moment it shows a picture's stamp may be. 0 for the screen test (a phone camera
          stamped on arrival is always late). The Pi camera's stamp belongs to the picture's TOP row, but the sensor
          reads the rows one after another over ~20 ms, so a light in the middle of the picture is captured ~10 ms
          after its stamp: the stamp can be EARLY. With guard 0 the first picture showing the switch would then sit in
          'pre', never be found, and the result would read ~0 instead of the true negative offset. LED runs: 0.1 s;
  window cells = the cells that move the right way (brighter after a switch to white), judged over ALL switches
          (median), so a cell that changed once for another reason (a hand, a shadow) does not count;
          FOLLOW mode (the LED, a hand-held camera): every switch gets its OWN spot -- the cells that moved the most
          plus a margin of one cell -- and the spot's TOTAL brightness is followed: it stays the same when the LED
          slides around inside the spot;
  first picture showing the switch = the first post picture whose window brightness has made half of its move.
  delay = its stamp - t.
The switches fall at random moments between two pictures, so the delays spread over one frame interval T:
  STAMP OFFSET = median(delay) - T/2 = how much later the stamp is than the middle of the picture's exposure,
  PLUS (screen test only) the screen's own delay (drawing + refresh, ~10-30 ms; one screen cannot separate the two).
  SHARP estimate: each switch also says offset >= (stamp of the picture before the first one showing it) - t. So the
  offset lies in [that, delay) for every switch; the value inside the most of these ranges is known to ~2T / switches
  (~1 ms for 60 switches) instead of the median's ~T / (2 sqrt(switches)) (~2 ms). It needs a still light: an LED.
"""
import math

import numpy as np

GRID = (16, 12)          # cells across, down


def cell_means(gray, grid=GRID):
    """A grey picture (any size) -> the mean brightness of grid[0] x grid[1] cells, flattened (float32)."""
    import cv2
    return cv2.resize(gray, grid, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def _windows(stamps, t, max_delay, pre_s, guard=0.0):
    pre = (stamps > t - guard - pre_s) & (stamps <= t - guard)
    post = np.nonzero((stamps > t - guard) & (stamps <= t + max_delay))[0]
    return pre, post


def cell_moves(stamps, cells, t, rising, max_delay=0.8, pre_s=0.25, guard=0.0):
    """How far every cell moved the RIGHT way after the switch at t (>= 0 = the right way): the max (switch to
    white) / min (to black) over the post pictures minus the median of the pre pictures. None: too few pictures."""
    pre, post = _windows(stamps, t, max_delay, pre_s, guard)
    if pre.sum() < 2 or len(post) < 2:
        return None
    s = 1.0 if rising else -1.0
    return (s * cells[post]).max(axis=0) - s * np.median(cells[pre], axis=0)


def first_picture(stamps, cells, t, rising, sel, max_delay=0.8, pre_s=0.25, min_jump=12.0, guard=0.0):
    """(index of the first picture that shows the switch at t, the move in grey levels) using the window cells
    sel (bool mask); None if the window did not move by min_jump."""
    pre, post = _windows(stamps, t, max_delay, pre_s, guard)
    if pre.sum() < 2 or len(post) < 2 or sel is None or not np.any(sel):
        return None
    s = 1.0 if rising else -1.0
    b = s * (cells[post][:, sel].mean(axis=1) - np.median(cells[pre][:, sel].mean(axis=1)))
    amp = float(b.max())
    if amp < min_jump:
        return None
    return int(post[np.nonzero(b >= 0.5 * amp)[0][0]]), amp


def seen_alone(stamps, cells, t, rising, max_delay=0.8, min_jump=12.0, guard=0.0):
    """Quick check for ONE switch (while aiming): did some cells move the right way, and when? -> index or None."""
    m = cell_moves(stamps, cells, t, rising, max_delay, guard=guard)
    if m is None or m.max() < min_jump:
        return None
    r = first_picture(stamps, cells, t, rising, m >= max(min_jump, 0.5 * float(m.max())), max_delay,
                      min_jump=min_jump, guard=guard)
    return None if r is None else r[0]


def window_cells(stamps, cells, flips, max_delay=0.8, min_jump=12.0, pre_s=0.25, guard=0.0):
    """The cells that show the blinking window: per switch the move of every cell (cell_moves), the MEDIAN over
    the switches; cells with >= half of the largest median move and >= min_jump. -> (mask or None, median moves)."""
    moves = [m for m in (cell_moves(stamps, cells, t, lev == 1, max_delay, pre_s, guard) for t, lev in flips)
             if m is not None]
    if len(moves) < 3:
        return None, None
    med = np.median(np.array(moves), axis=0)
    if med.max() < min_jump:
        return None, med
    return med >= max(min_jump, 0.5 * float(med.max())), med


def _grow(mask, grid=GRID):
    """cells (flat bool) -> the same cells plus their 8 neighbours: a spot with a margin of one cell"""
    gx, gy = grid
    m = np.asarray(mask, bool).reshape(gy, gx)
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + gy, dx:dx + gx]
    return out.ravel()


def follow_picture(stamps, cells, t, rising, max_delay=0.8, pre_s=0.25, guard=0.0, min_jump=12.0, grid=GRID):
    """FOLLOW mode (a small light, a hand-held camera): the light's spot for THIS switch -- the cells that moved the
    right way by >= half of the biggest move, plus a margin of one cell -- and the spot's TOTAL brightness, which
    stays the same when the light slides around inside the spot. The first post picture whose total has made half of
    its move shows the switch. -> (picture index, biggest cell move, spot mask, (row, column) of the light in cells),
    or None (too few pictures, or no cell moved by min_jump)."""
    pre, post = _windows(stamps, t, max_delay, pre_s, guard)
    if pre.sum() < 2 or len(post) < 2:
        return None
    s = 1.0 if rising else -1.0
    move = (s * cells[post]).max(axis=0) - s * np.median(cells[pre], axis=0)
    top = float(move.max())
    if top < min_jump:
        return None
    core = move >= 0.5 * top
    spot = _grow(core, grid)
    b = s * (cells[post][:, spot].sum(axis=1) - np.median(cells[pre][:, spot].sum(axis=1)))
    amp = float(b.max())
    if amp <= 0:
        return None
    i = int(post[np.nonzero(b >= 0.5 * amp)[0][0]])
    wgt = np.where(core, move, 0.0)
    k = np.arange(len(move))
    pos = (float((wgt * (k // grid[0])).sum() / wgt.sum()), float((wgt * (k % grid[0])).sum() / wgt.sum()))
    return i, top, spot, pos


def led_polarity(stamps, cells, flips, min_jump=12.0):
    """Which written level makes the light BRIGHTER, read from the pictures themselves: for every switch the cell
    that changed the most between 0.35 .. 0.10 s before and 0.10 .. 0.30 s after it (clear of any stamp offset),
    and a vote weighted by that change. A shaking hand changes cells both ways (its votes cancel); the switches all
    vote the same way. -> 'normal' (1 = brighter) or 'inverted' (0 = brighter: the Pi 5's green LED, 2 Dec)"""
    vote = 0.0
    for t, lev in flips:
        b = cells[(stamps > t - 0.35) & (stamps <= t - 0.10)]
        a = cells[(stamps > t + 0.10) & (stamps <= t + 0.30)]
        if len(b) < 2 or len(a) < 2:
            continue
        m = np.median(a, axis=0) - np.median(b, axis=0)
        j = int(np.argmax(np.abs(m)))
        if abs(m[j]) >= min_jump:
            vote += m[j] if lev == 1 else -m[j]
    return 'inverted' if vote < 0 else 'normal'


def sharp_offset(lo, hi, near=math.nan, step=5e-5):
    """Every switch says: offset in [lo, hi) = [stamp of the picture before the first one showing it - t, delay).
    -> (the middle of the stretch inside the most of these ranges -- of several, the one nearest `near` --, how many
    ranges contain it, the stretch's width) [s]."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ok = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
    lo, hi = lo[ok], hi[ok]
    if len(lo) < 3:
        return math.nan, 0, math.nan
    step = max(step, (hi.max() - lo.min()) / 200000)
    x = np.arange(lo.min(), hi.max() + step, step)
    cnt = ((x[:, None] >= lo[None, :]) & (x[:, None] < hi[None, :])).sum(axis=1)
    on = (cnt == cnt.max()).astype(np.int8)
    edge = np.diff(np.concatenate(([0], on, [0])))
    starts, ends = np.nonzero(edge == 1)[0], np.nonzero(edge == -1)[0]           # stretches x[start:end]
    mids = (x[starts] + x[ends - 1]) / 2
    k = int(np.argmin(np.abs(mids - near))) if np.isfinite(near) else 0
    return float(mids[k]), int(cnt.max()), float(x[ends[k] - 1] - x[starts[k]] + step)


def clock_map(t_src, t_arr, chunk=8):
    """The flasher's clock -> ours. arrival - source time = offset + drift * (source - source[0]) + transport delay
    (>= 0, usually < 1 ms). The lower envelope (the smallest difference in every chunk of switches) fitted with a
    straight line, shifted so that no switch arrives before it happened. -> (offset, drift, t0); our time of a
    switch = t_src + offset + drift * (t_src - t0)."""
    t_src = np.asarray(t_src, float)
    d = np.asarray(t_arr, float) - t_src
    t0 = float(t_src[0]) if len(t_src) else 0.0
    if len(d) < 2 * chunk:
        return (float(d.min()) if len(d) else 0.0), 0.0, t0
    xs, ys = [], []
    for i in range(0, len(d) - chunk + 1, chunk):
        k = i + int(np.argmin(d[i:i + chunk]))
        xs.append(t_src[k] - t0)
        ys.append(d[k])
    drift, off = np.polyfit(xs, ys, 1)
    resid = d - (off + drift * (t_src - t0))
    return float(off + min(0.0, float(resid.min()))), float(drift), t0


def _pct(x, q):
    return float(np.percentile(x, q)) if len(x) else math.nan


def analyze(stamps, recv, cells, dup, flips, dets=None, max_delay=0.8, min_jump=12.0, grid=GRID, pre_s=0.25,
            guard=0.0, follow=False, interval='mean', gap_check=False, polarity='normal'):
    """stamps, recv: (N,) seconds; cells: (N, C); dup: (N,) bool (= the same picture as the message before);
    flips: [(t, level)] (level 1 = white / LED on) in the stamps' clock; dets: (M, >= 2) [stamp, receive time,
    (latency_ms)] of the detection messages, or None. pre_s, guard: the windows (see the top); follow: every switch
    its own spot (the LED), else one set of window cells for all; interval: 'mean' or 'median' frame interval (a
    dropped frame does not bias the median); gap_check: drop a switch whose first picture follows a missing one;
    polarity: 'normal' (level 1 = brighter), 'inverted' (level 0 = brighter: the Pi 5's green LED lights when its
    brightness file says 0, found 2 Dec) or 'auto' (both tried, the one that sees more switches wins).
    -> dict (seconds), incl. 'rows' per switch: [t, level (1 = brighter), delay stamp, delay receive, move, picture
    index] (NaN = not seen)."""
    if polarity == 'auto':
        polarity = led_polarity(np.asarray(stamps, float), np.asarray(cells, float).reshape(len(stamps), -1),
                                flips, min_jump)
    if polarity == 'inverted':
        flips = [(t, 1 - lev) for t, lev in flips]
    stamps = np.asarray(stamps, float)
    recv = np.asarray(recv, float)
    cells = np.asarray(cells, float).reshape(len(stamps), -1)
    dup = np.asarray(dup, bool)
    o = np.argsort(stamps, kind='stable')
    stamps, recv, cells, dup = stamps[o], recv[o], cells[o], dup[o]
    nan = math.nan
    res = dict(n_pictures=len(stamps), n_flips=len(flips), n_duplicates=int(dup.sum()), rate_hz=nan,
               frame_interval=nan, transport_median=nan, transport_p95=nan, seen=0, window_cells=0,
               n_cells=cells.shape[1] if cells.ndim == 2 else 0, offset=nan, delay_median=nan, delay_min=nan,
               delay_p5=nan, delay_p95=nan, recv_delay_median=nan, rows_delay=(nan, nan), boxes_delay_median=nan,
               boxes_delay_p95=nan, n_detection_msgs=0, yolo_latency_ms_median=nan, sel=None, cell_delay=None,
               order=o, follow=bool(follow), gaps=0, offset_se=nan, sharp=nan, sharp_n=0, sharp_width=nan,
               sharp_parts={}, led_pos=None, spot_count=None, spot_masks=None, polarity=polarity)
    if len(stamps) >= 2 and stamps[-1] > stamps[0]:
        res['rate_hz'] = (len(stamps) - 1) / (stamps[-1] - stamps[0])
        u = stamps[~dup]
        if len(u) >= 2:
            res['frame_interval'] = (float(np.median(np.diff(u))) if interval == 'median'
                                     else (u[-1] - u[0]) / (len(u) - 1))
        tr = recv - stamps
        res['transport_median'], res['transport_p95'] = float(np.median(tr)), _pct(tr, 95)
    T = res['frame_interval'] if np.isfinite(res['frame_interval']) else 0.04
    sel = None
    if not follow and len(stamps):
        sel, _ = window_cells(stamps, cells, flips, max_delay, min_jump, pre_s, guard)
    rows, pos = [], []
    spots = np.zeros((len(flips), res['n_cells']), bool)
    for k, (t, lev) in enumerate(flips):
        r, p = None, (nan, nan)
        if follow and len(stamps):
            fr = follow_picture(stamps, cells, t, lev == 1, max_delay, pre_s, guard, min_jump, grid)
            if fr is not None:
                r, spots[k], p = (fr[0], fr[1]), fr[2], fr[3]
        elif sel is not None:
            r = first_picture(stamps, cells, t, lev == 1, sel, max_delay, pre_s, min_jump, guard)
        if r is not None and gap_check and (r[0] == 0 or stamps[r[0]] - stamps[r[0] - 1] > 1.5 * T):
            res['gaps'] += 1                     # the picture that would have shown it may be missing
            r = None
        if r is None:
            rows.append((t, lev, nan, nan, nan, nan))
            pos.append((nan, nan))
        else:
            i, amp = r
            rows.append((t, lev, stamps[i] - t, recv[i] - t, amp, i))
            pos.append(p)
    rows = np.array(rows, float).reshape(-1, 6)
    pos = np.array(pos, float).reshape(-1, 2)
    seen = ~np.isnan(rows[:, 2])
    # far-off delays: something else changed the window's cells (a hand in front, the phone moved) -> not counted.
    # A real delay lies within one frame interval of the median (two when the stamps come from a timer).
    if seen.sum() >= 3:
        far = seen & (np.abs(rows[:, 2] - np.median(rows[seen, 2])) > 2.5 * T)
        rows[far, 2:] = np.nan
        res['far_off'] = int(far.sum())
        seen = ~np.isnan(rows[:, 2])
    else:
        res['far_off'] = 0
    res.update(rows=rows, sel=sel, seen=int(seen.sum()), window_cells=int(sel.sum()) if sel is not None else 0)
    if follow:
        spots[~seen] = False
        res.update(spot_masks=spots, spot_count=spots.sum(axis=0))
    if seen.sum() >= 3:
        d = rows[seen, 2]
        res.update(delay_median=float(np.median(d)), delay_min=float(d.min()), delay_p5=_pct(d, 5),
                   delay_p95=_pct(d, 95), recv_delay_median=float(np.median(rows[seen, 3])))
        res['offset'] = res['delay_median'] - res['frame_interval'] / 2
        res['offset_se'] = res['frame_interval'] / (2 * math.sqrt(seen.sum()))
        idx = rows[seen, 5].astype(int)
        tt, lev = rows[seen, 0], rows[seen, 1]
        lo = np.where(idx > 0, stamps[np.maximum(idx - 1, 0)], np.nan) - tt
        hi = stamps[idx] - tt
        # a saturated (too bright) spot shows a switch to ON a little early and to OFF a little late: the two
        # directions are estimated apart and averaged, which cancels that
        parts = {name: sharp_offset(lo[m], hi[m], res['offset'])
                 for name, m in (('on', lev == 1), ('off', lev == 0)) if m.sum() >= 5}
        res['sharp_parts'] = parts
        if len(parts) == 2:
            res['sharp'] = (parts['on'][0] + parts['off'][0]) / 2
            res['sharp_n'] = parts['on'][1] + parts['off'][1]
            res['sharp_width'] = max(parts['on'][2], parts['off'][2])
        else:
            res['sharp'], res['sharp_n'], res['sharp_width'] = sharp_offset(lo, hi, res['offset'])
        if follow:
            ps = pos[seen]
            gx, gy = grid
            res['led_pos'] = ((float(np.mean(ps[:, 1])) + 0.5) / gx, (float(np.mean(ps[:, 0])) + 0.5) / gy,
                              float(np.std(ps[:, 1])) / gx, float(np.std(ps[:, 0])) / gy)
        else:
            res['cell_delay'] = _cell_delays(stamps, cells, rows[seen], sel, res['delay_median'],
                                             res['frame_interval'], max_delay, pre_s, guard)
            gx = grid[0]
            cd = res['cell_delay']
            if cd is not None and len(cd) == gx * grid[1]:
                by_row = [np.nanmean(cd[r * gx:(r + 1) * gx]) for r in range(grid[1])
                          if np.any(~np.isnan(cd[r * gx:(r + 1) * gx]))]
                if len(by_row) >= 2:
                    res['rows_delay'] = (float(by_row[0]), float(by_row[-1]))
    if dets is not None and len(dets):
        dd = np.asarray(dets, float).reshape(len(dets), -1)
        x = dd[:, 1] - dd[:, 0]
        res.update(boxes_delay_median=float(np.median(x)), boxes_delay_p95=_pct(x, 95), n_detection_msgs=len(dd))
        if dd.shape[1] >= 3:
            res['yolo_latency_ms_median'] = float(np.median(dd[:, 2]))
    return res


def _cell_delays(stamps, cells, rows, sel, med, T, max_delay, pre_s=0.25, guard=0.0):
    """Mean delay of every window cell on its own (its own half-way crossing); far-off values (> 2 frames from the
    overall median) dropped. Shows WHERE in the picture the switch arrives first (rolling shutter: top rows first)."""
    out = np.full(cells.shape[1], np.nan)
    if sel is None:
        return out
    per = {c: [] for c in np.nonzero(sel)[0]}
    for t, lev in rows[:, :2]:
        pre, post = _windows(stamps, t, max_delay, pre_s, guard)
        if pre.sum() < 2 or len(post) < 2:
            continue
        s = 1.0 if lev == 1 else -1.0
        base = np.median(cells[pre], axis=0)
        for c in per:
            b = s * (cells[post, c] - base[c])
            if b.max() <= 0:
                continue
            k = np.nonzero(b >= 0.5 * b.max())[0][0]
            d = stamps[post[k]] - t
            if abs(d - med) <= 2 * T:
                per[c].append(d)
    for c, v in per.items():
        if len(v) >= 3:
            out[c] = float(np.mean(v))
    return out


def report_lines(res, pipe=None, source='screen'):
    """The result in plain words (one string per line). source 'led': the LED test's wording (no screen delay,
    one decimal, the sharp estimate, where the LED was)."""
    led = source == 'led'

    def ms(x):
        if x is None or not np.isfinite(x):
            return 'n/a'
        return f'{x * 1000:.1f} ms' if led else f'{x * 1000:.0f} ms'

    L = [f"pictures: {res['n_pictures']} ({res['rate_hz']:.1f} per s), {res['n_duplicates']} of them DUPLICATES "
         f"(the same picture sent again); one NEW picture every {res['frame_interval'] * 1000:.1f} ms"
         + (' (median interval)' if led else '')]
    if led:
        L.append(f"a tiny picture reached the recorder {ms(res['transport_median'])} after its stamp (p95 "
                 f"{ms(res['transport_p95'])}): camera + cam_detect's reader + UDP")
    else:
        L.append(f"a picture arrives here {ms(res['transport_median'])} after its stamp (p95 {ms(res['transport_p95'])})")
    if pipe is not None:
        L.append(f"switch reports: {pipe}")
    if led:
        skipped = []
        if res.get('unusable'):
            skipped.append(f"{res['unusable']} unusable (the Pi paused during the switch; not analysed)")
        if res.get('gaps'):
            skipped.append(f"{res['gaps']} next to a missing picture")
        if res.get('far_off'):
            skipped.append(f"{res['far_off']} far off the others (the camera moved at that moment?)")
        L.append(f"switches seen in the camera picture: {res['seen']} of {res['n_flips']}"
                 + (f"; not counted: {', '.join(skipped)}" if skipped else ''))
        if res.get('polarity') == 'inverted':
            L.append("the LED lights up when its brightness file is written 0 (wired the other way round; the "
                     "analysis found that from the pictures)")
    else:
        L.append(f"switches seen in the camera picture: {res['seen']} of {res['n_flips']} "
                 f"(the window covers {res['window_cells']} of {res['n_cells']} picture cells)"
                 + (f"; {res['far_off']} more were far off the others and not counted (a hand in front? the camera "
                    f"moved?)" if res.get('far_off') else ''))
    if res['seen'] >= 3 and led:
        L += [f"switch -> STAMP of the first picture showing it: median {ms(res['delay_median'])}, min "
              f"{ms(res['delay_min'])}, p5-p95 {ms(res['delay_p5'])} - {ms(res['delay_p95'])} "
              f"(spread of one frame interval = normal; negative = the stamp is before the switch)",
              f"STAMP OFFSET = median - half a frame interval = {ms(res['offset'])} (+- {ms(res['offset_se'])}): "
              f"the stamp is this much LATER than the moment the picture shows (negative = EARLIER); the LED "
              f"switches within microseconds, so nothing else is in it",
              f"sharper estimate: {ms(res['sharp'])} -- the value {res['sharp_n']} of {res['seen']} switches agree on "
              f"(the picture before the first one showing a switch was taken before it); the stretch they agree on "
              f"is {ms(res['sharp_width'])} wide"]
        parts = res.get('sharp_parts') or {}
        if len(parts) == 2:
            L.append(f"  = the mean of LED turning ON {ms(parts['on'][0])} and OFF {ms(parts['off'][0])}; they differ "
                     f"by {ms(abs(parts['on'][0] - parts['off'][0]))} (an over-bright spot shows ON a little early and "
                     f"OFF a little late; the mean cancels that)")
        if res.get('led_pos'):
            x, y, sx, sy = res['led_pos']
            L.append(f"the LED was at x {x * 100:.0f} %, y {y * 100:.0f} % of the picture (0 % = left / top); it "
                     f"moved by {sx * 100:.0f} % / {sy * 100:.0f} % (1 sd). The offset is for THAT row: the camera "
                     f"reads the rows one after another, top first")
        if np.isfinite(res['sharp']):
            L.append(f"to correct it: cam_detect.py --stamp-offset-ms {-res['sharp'] * 1000:.1f} (that is ADDED to "
                     f"every stamp, so the sign is flipped)")
    elif res['seen'] >= 3:
        L += [f"switch -> STAMP of the first picture showing it: median {ms(res['delay_median'])}, min "
              f"{ms(res['delay_min'])}, p5-p95 {ms(res['delay_p5'])} - {ms(res['delay_p95'])} "
              f"(spread of one frame interval = normal)",
              f"switch -> RECEIVED here: median {ms(res['recv_delay_median'])}",
              f"STAMP OFFSET = median - half a frame interval = {ms(res['offset'])}: the stamp is this much LATER "
              f"than the moment the picture shows (incl. the screen's own delay, ~10-30 ms)"]
        top, bottom = res['rows_delay']
        if np.isfinite(top) and np.isfinite(bottom):
            L.append(f"inside the picture: the window's top row shows the switch {ms(top)}, its bottom row "
                     f"{ms(bottom)} after it" + (" -> rolling shutter: the camera reads the rows one after another"
                                                 if abs(bottom - top) > 0.003 else " (no visible rolling shutter)"))
    if res['n_detection_msgs']:
        L.append(f"boxes (/camera/detections, {res['n_detection_msgs']} messages): arrive {ms(res['boxes_delay_median'])}"
                 f" after the picture's stamp (p95 {ms(res['boxes_delay_p95'])}); YOLO's own latency_ms median "
                 f"{res['yolo_latency_ms_median']:.0f} ms")
        if res['seen'] >= 3:
            L.append(f"TOTAL: a cone box reaches the fusion node about {ms(res['offset'] + res['boxes_delay_median'])}"
                     f" after the moment its picture shows")
    return L


def plot(res, stamps, cells, path, title='', grid=GRID):
    """latency.png: delays (histogram), the window brightness around a few switches, where the window is."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    stamps = np.asarray(stamps, float)[res['order']]
    cells = np.asarray(cells, float).reshape(len(stamps), -1)[res['order']]
    rows, sel = res['rows'], res['sel']
    follow = res.get('follow') and res.get('spot_masks') is not None
    seen = ~np.isnan(rows[:, 2])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1.0, 1.4, 0.8]))
    d = rows[seen, 2] * 1000
    if len(d):
        bw, f = (2, '.1f') if follow else (5, '.0f')
        ax[0].hist(d, bins=np.arange(np.floor(d.min()) - bw, np.ceil(d.max()) + 2 * bw, bw), color='tab:blue')
        ax[0].axvline(res['delay_median'] * 1000, color='k', label=f"median {res['delay_median'] * 1000:{f}} ms")
        ax[0].axvline(res['offset'] * 1000, color='tab:red', ls='--',
                      label=f"stamp offset {res['offset'] * 1000:{f}} ms (median - T/2)")
        if follow and np.isfinite(res.get('sharp', math.nan)):
            ax[0].axvline(res['sharp'] * 1000, color='tab:green', ls=':',
                          label=f"sharper estimate {res['sharp'] * 1000:.1f} ms")
        ax[0].legend(fontsize=8)
    ax[0].set_xlabel('switch -> stamp of the first picture showing it [ms]')
    ax[0].set_ylabel('switches')
    ax[0].set_title(f"{res['seen']} of {res['n_flips']} switches seen", fontsize=10)
    if seen.any() and (sel is not None or follow):
        k = np.nonzero(seen)[0][len(np.nonzero(seen)[0]) // 2]
        if follow:
            b = cells[:, res['spot_masks'][k]].sum(axis=1)
            ylabel = "LED spot brightness (sum of its cells)"
        else:
            b = cells[:, sel].mean(axis=1)
            ylabel = 'window brightness (grey level)'
        t0 = rows[k, 0] - 0.6
        m = (stamps >= t0) & (stamps <= t0 + 4.0)
        ax[1].plot(stamps[m] - t0, b[m], '.-', color='0.4', ms=4, lw=0.8, label='pictures (at their stamp)')
        first = True
        for t, lev, dl, _, _, i in rows:
            if t0 <= t <= t0 + 4.0:
                ax[1].axvline(t - t0, color='tab:orange' if lev == 1 else 'k', ls='--', lw=1,
                              label='switch' if first else None)
                first = False
                if np.isfinite(i):
                    ax[1].plot(stamps[int(i)] - t0, b[int(i)], 'o', color='tab:red', ms=7, mfc='none',
                               label='first picture showing it' if t == rows[k, 0] else None)
        ax[1].legend(fontsize=8, loc='upper right')
        ax[1].set_ylabel(ylabel)
    else:
        ax[1].set_ylabel('window brightness (grey level)')
    ax[1].set_xlabel('time [s]')
    ax[1].set_title('switches (dashed) and the pictures that show them', fontsize=10)
    if follow:
        img = np.asarray(res['spot_count'], float).reshape(grid[1], grid[0])
        im = ax[2].imshow(np.ma.masked_equal(img, 0), cmap='viridis')
        fig.colorbar(im, ax=ax[2], fraction=0.035, label='switches with the cell in the LED spot')
        ax[2].set_title('where the LED was in the picture', fontsize=9)
    else:
        cd = res['cell_delay']
        if cd is not None:
            img = (cd * 1000).reshape(grid[1], grid[0])
            im = ax[2].imshow(np.ma.masked_invalid(img), cmap='viridis')
            fig.colorbar(im, ax=ax[2], fraction=0.035, label='mean delay of the cell [ms]')
        ax[2].set_title('where the window is in the picture\n(colour = when each cell shows the switch)', fontsize=9)
    ax[2].set_xticks([])
    ax[2].set_yticks([])
    ax[2].set_xlabel(f'the camera picture ({grid[0]} x {grid[1]} cells)', fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
