"""test_latency_probe.py -- the latency test's maths (latency_analysis) on SYNTHETIC camera pictures with a KNOWN delay.
Run: python3 test/test_latency_probe.py   (or pytest). Needs numpy only.

The synthetic camera films the blinking window like the real chain: a picture shows the light at the middle of its
exposure (a switch inside the exposure gives a mix), the screen shows a switch display_s late, the picture arrives
latency_s after it was taken, and it is stamped either on arrival or -- like camera_publisher camera_node today --
by a 30 Hz timer when it is PUBLISHED (late by up to one timer period, sometimes the same picture twice).
"""
import math
import os
import sys
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sensor_fusion import latency_analysis as la      # noqa: E402

GX, GY = la.GRID


def synth(latency=0.110, display=0.020, fps=29.97, timer_hz=30.0, stamp='timer', n_flips=60, window=(3, 10, 2, 9),
          ae=False, noise=1.5, exposure=0.010, hidden=(), seed=0):
    """-> stamps, recv, cells, dup, flips [(t, level)], expected stamp offset."""
    rng = np.random.default_rng(seed)
    t, flips, level = 1.0, [], 0
    for _ in range(n_flips):
        t += rng.uniform(0.9, 1.5)
        level = 1 - level
        flips.append((t, level))
    t_end = t + 1.5
    ft = np.array([f[0] for f in flips])
    fl = np.array([f[1] for f in flips])

    def light(tt):                      # the window's luminance at time tt (the screen is display late)
        k = np.searchsorted(ft + display, tt, side='right') - 1
        lev = np.where(k >= 0, fl[np.clip(k, 0, None)], 0)
        return np.where(lev == 1, 230.0, 20.0)

    c = np.arange(0.2, t_end, 1.0 / fps) + rng.uniform(0, 1.0 / fps)          # middles of the exposures
    win = np.mean([light(c + s) for s in np.linspace(-exposure / 2, exposure / 2, 9)], axis=0)
    for k in hidden:                    # something in front of the window around switch k
        win[(c > ft[k] - 0.3) & (c < ft[k] + 0.6)] = 100.0
    mask = np.zeros((GY, GX), bool)
    x0, x1, y0, y1 = window
    mask[y0:y1, x0:x1] = True
    mask = mask.ravel()
    n_win = mask.sum()
    G, frames = 1.0, []
    for j in range(len(c)):
        if ae:                          # auto exposure: the gain drifts so that the picture's mean becomes 100
            target = 100.0 / ((win[j] * n_win + 100.0 * (mask.size - n_win)) / mask.size)
            G += (np.clip(target, 0.3, 3.0) - G) * (1 - math.exp(-(1.0 / fps) / 0.4))
        f = np.where(mask, win[j], 100.0) * G + rng.normal(0, noise, mask.size)
        frames.append(np.clip(f, 0, 255))
    arrive = c + latency
    stamps, recv, cells, dup = [], [], [], []
    if stamp == 'arrival':
        for j in range(len(c)):
            stamps.append(arrive[j])
            recv.append(arrive[j] + 0.002)
            cells.append(frames[j])
            dup.append(False)
        expected = display + latency
    else:
        tau = arrive[0] + rng.uniform(0, 1.0 / timer_hz)
        last = None
        while tau < arrive[-1]:
            j = int(np.searchsorted(arrive, tau, side='right')) - 1
            if j >= 0:
                stamps.append(tau)
                recv.append(tau + 0.002)
                cells.append(frames[j])
                dup.append(j == last)
                last = j
            tau += 1.0 / timer_hz
        expected = display + latency + 0.5 / timer_hz
    return (np.array(stamps), np.array(recv), np.array(cells), np.array(dup), flips, expected)


def check_offset(res, expected, tol=0.007):
    assert abs(res['offset'] - expected) < tol, f"offset {res['offset'] * 1000:.1f} ms, expected {expected * 1000:.1f} ms"


def test_timer_stamped_chain():
    """camera_node today: stamped when the 30 Hz timer publishes -> offset = display + latency + half a timer period;
    the duplicates are counted."""
    s, r, c, d, f, exp = synth(stamp='timer')
    res = la.analyze(s, r, c, d, f)
    print(f'    timer-stamped: offset {res["offset"] * 1000:.1f} ms (expected {exp * 1000:.1f}), seen {res["seen"]} '
          f'of {res["n_flips"]}, duplicates {res["n_duplicates"]} of {res["n_pictures"]}, window cells '
          f'{res["window_cells"]}')
    check_offset(res, exp)
    assert res['seen'] >= 58
    assert res['n_duplicates'] == int(d.sum()) and res['n_duplicates'] > 0
    assert res['window_cells'] == 49


def test_arrival_stamped_chain():
    """Stamped when the picture arrives (the fix): offset = display + latency, no duplicates."""
    s, r, c, d, f, exp = synth(stamp='arrival', latency=0.080, seed=1)
    res = la.analyze(s, r, c, d, f)
    print(f'    arrival-stamped: offset {res["offset"] * 1000:.1f} ms (expected {exp * 1000:.1f}), seen {res["seen"]}')
    check_offset(res, exp)
    assert res['n_duplicates'] == 0 and res['seen'] >= 58


def test_auto_exposure_small_window():
    """The phone's auto exposure fights the blinking (the levels drift back) and the window covers only 12 cells."""
    s, r, c, d, f, exp = synth(ae=True, window=(10, 14, 6, 9), seed=2)
    res = la.analyze(s, r, c, d, f)
    print(f'    auto exposure, 12-cell window: offset {res["offset"] * 1000:.1f} ms (expected {exp * 1000:.1f}), '
          f'seen {res["seen"]}, window cells {res["window_cells"]}')
    check_offset(res, exp)
    assert res['seen'] >= 57 and res['window_cells'] == 12


def test_hidden_switches():
    """5 switches hidden (a hand in front until 0.6 s after the switch): the window 'changes' only when the hand goes
    away -> far-off delays, not counted; the rest is not disturbed."""
    s, r, c, d, f, exp = synth(hidden=(10, 20, 30, 40, 50), seed=3)
    res = la.analyze(s, r, c, d, f)
    rows = res['rows']
    print(f'    5 hidden: seen {res["seen"]} of {res["n_flips"]}, far off {res["far_off"]}, offset '
          f'{res["offset"] * 1000:.1f} ms')
    assert all(np.isnan(rows[k, 2]) for k in (10, 20, 30, 40, 50))
    assert res['seen'] >= 53 and res['far_off'] >= 4
    assert any('far off' in x for x in la.report_lines(res))
    check_offset(res, exp)


def test_window_not_in_view():
    """The camera does not see the window: nothing seen, no crash, the report says so."""
    s, r, c, d, f, _ = synth(window=(0, 0, 0, 0), seed=4)
    res = la.analyze(s, r, c, d, f)
    lines = la.report_lines(res)
    assert res['seen'] == 0 and math.isnan(res['offset'])
    assert any('0 of 60' in x for x in lines)


def test_clock_map():
    """The flasher's clock: other offset + 40 ppm drift; reports arrive 0.1-3 ms late -> switch times within 0.3 ms."""
    rng = np.random.default_rng(5)
    t_ours = np.cumsum(rng.uniform(0.9, 1.5, 120)) + 1000.0
    t_src = (t_ours - 1000.0) * (1 - 40e-6) + 3.7                      # the flasher's clock
    arr = t_ours + rng.uniform(0.0001, 0.003, len(t_ours))
    off, drift, t0 = la.clock_map(t_src, arr)
    back = t_src + off + drift * (t_src - t0)
    err = np.abs(back - t_ours).max()
    print(f'    clock map: drift {drift * 1e6:.1f} ppm (true 40), worst switch time error {err * 1000:.2f} ms')
    assert err < 0.0003


# ---- the LED test (pi_camera/led_probe.py, 2026-12-02): a small light, a rolling-shutter camera, a hand-held camera
TH_W, TH_H = 80, 60                     # led_probe's tiny pictures: 5 x 5 pixels per cell
LED_OPTS = dict(max_delay=0.3, pre_s=0.25, guard=0.1, follow=True, interval='median', gap_check=True)


def synth_led(bias=0.002, readout=0.022, exposure=0.004, fps=30.0, n_flips=120, led_xy=(41.0, 29.0), shake=0.3,
              drift=4.0, drop_first=(), drop_rate=0.0, shakes=(), sweep=0.0, amp=600.0, noise=2.0, seed=0):
    """The Pi camera filming the green LED, recorded like led_probe does. The sensor reads the rows one after another
    over `readout` (rolling shutter): row y of a frame starting at s is exposed during [r - exposure, r] with
    r = s + (y + 0.5) / TH_H * readout. Stamp = s + bias. The LED is a blurry spot (sigma 2.5 px, saturating at 255)
    at led_xy [px], wobbling by ~2 x `shake` px (a hand) and drifting `drift` px over the run. drop_first: switches
    whose first picture showing them the camera loses; drop_rate: more lost pictures at random; shakes: switches
    where the hand jerks the camera 8 px sideways from 50 ms before to 200 ms after; sweep: the hand moves the camera
    back and forth by +- sweep px, once a second.
    -> stamps, recv, cells, dup, flips, expected stamp offset (for the LED's mean row), info"""
    rng = np.random.default_rng(seed)
    t, flips, level = 1.0, [], 0
    for _ in range(n_flips):
        t += rng.uniform(0.9, 1.5)
        level = 1 - level
        flips.append((t, level))
    ft = np.array([f[0] for f in flips])
    fl = np.array([f[1] for f in flips])
    T = 1.0 / fps
    s = np.arange(0.4, t + 1.0, T)                       # frame starts (the sensor clock is steady)
    s = s + rng.normal(0, 2e-5, len(s))
    n = len(s)
    w = np.zeros((n, 2))                                 # the hand's wobble (AR(1)) + a slow drift
    for k in range(1, n):
        w[k] = 0.9 * w[k - 1] + rng.normal(0, shake, 2)
    pos = np.array(led_xy) + w + np.outer(np.linspace(0, 1, n), [drift * 0.8, drift * 0.6])
    pos[:, 0] += sweep * (2 * np.abs(2 * (s % 1.0) - 1) - 1)          # triangle wave, 1 s period
    for k in shakes:
        pos[(s > ft[k] - 0.05) & (s < ft[k] + 0.2), 0] += 8.0
    ys = np.arange(TH_H)
    xs = np.arange(TH_W)

    def on_fraction(a, b):                               # share of [a, b] with the LED on
        k = np.searchsorted(ft, b, side='right') - 1
        state_b = np.where(k >= 0, fl[np.clip(k, 0, None)], 0)
        tk = np.where(k >= 0, ft[np.clip(k, 0, None)], -1.0)
        inside = tk > a
        frac = state_b.astype(float)
        part_on = np.clip((b - tk) / (b - a), 0, 1)
        frac = np.where(inside & (state_b == 1), part_on, frac)
        frac = np.where(inside & (state_b == 0), 1 - part_on, frac)
        return frac

    keep = np.ones(n, bool)
    mid0 = (pos[0, 1] + 0.5) / TH_H * readout - exposure / 2         # LED row's exposure middle after s
    for k in drop_first:
        keep[int(np.searchsorted(s + mid0, ft[k], side='right'))] = False
    keep &= rng.random(n) >= drop_rate
    cells, stamps = [], []
    bg = 25.0 + 10.0 * xs[None, :] / TH_W + 0 * ys[:, None]
    for j in np.nonzero(keep)[0]:
        r = s[j] + (ys + 0.5) / TH_H * readout
        frac = on_fraction(r - exposure, r)                          # per row
        g = np.exp(-(((xs[None, :] - pos[j, 0]) ** 2) + ((ys[:, None] - pos[j, 1]) ** 2)) / (2 * 2.5 ** 2))
        img = np.clip(bg + amp * g * frac[:, None] + rng.normal(0, noise, (TH_H, TH_W)), 0, 255)
        cells.append(img.reshape(12, 5, 16, 5).mean(axis=(1, 3)).ravel())
        stamps.append(s[j] + bias)
    stamps = np.array(stamps)
    ybar = float(np.mean(pos[keep, 1]))
    expected = bias - (ybar + 0.5) / TH_H * readout + exposure / 2
    info = dict(T=T, ybar=ybar, xbar=float(np.mean(pos[keep, 0])), lost=int((~keep).sum()))
    return stamps, stamps + 0.005, np.array(cells), np.zeros(len(stamps), bool), flips, expected, info


def test_sharp_offset():
    """Each switch gives a range [picture before - t, delay) that holds the offset; the stretch ALL ranges share
    holds it too and is ~2T / switches wide; two wrong ranges do not move it. Over 200 runs of 60 switches it is
    ~5 x sharper than the median estimate (~2.1 ms, 1 sd)."""
    rng = np.random.default_rng(10)
    T, off = 0.0333, -0.0072
    errs = []
    for k in range(200):
        ph = rng.uniform(0, T, 60)                     # where the switch fell between two pictures
        lo, hi = off + ph - T, off + ph                # delay = off + ph lies in (off, off + T]
        if k == 0:
            v, cnt, width = la.sharp_offset(np.append(lo, [0.05, 0.06]), np.append(hi, [0.05 + T, 0.06 + T]),
                                            near=0.0)   # + two wrong ranges
            assert cnt == 60 and lo.max() <= v < hi.min() and abs(width - (hi.min() - lo.max())) < 2e-4
        errs.append(abs(la.sharp_offset(lo, hi)[0] - off))
    print(f'    sharp estimate, 60 switches: error median {np.median(errs) * 1000:.2f} ms, 95 % '
          f'{np.percentile(errs, 95) * 1000:.2f} ms (median estimate: {T / (2 * np.sqrt(60)) * 1000:.1f} ms 1 sd)')
    assert np.median(errs) < 0.0007 and np.percentile(errs, 95) < 0.0025


def test_led_early_stamps():
    """The Pi camera case: the stamp is tied to the top row, the LED sits in the middle of the picture -> the stamp
    is ~7 ms EARLY. The LED analysis finds it (median and sharp estimate) and where the LED was."""
    s, r, c, d, f, exp, info = synth_led(bias=0.002, seed=11)
    res = la.analyze(s, r, c, d, f, None, min_jump=12.0, **LED_OPTS)
    print(f'    early stamps: offset {res["offset"] * 1000:.1f} ms +- {res["offset_se"] * 1000:.1f}, sharp '
          f'{res["sharp"] * 1000:.2f} ms ({res["sharp_n"]} agree, {res["sharp_width"] * 1000:.2f} ms wide), expected '
          f'{exp * 1000:.2f} ms; seen {res["seen"]} of {res["n_flips"]}; LED at {res["led_pos"]}')
    assert exp < -0.004                                   # really an early stamp
    assert res['seen'] >= 115
    assert abs(res['offset'] - exp) < 0.0035
    assert abs(res['sharp'] - exp) < 0.001
    x, y, _, _ = res['led_pos']
    assert abs(x * TH_W - info['xbar']) < 3 and abs(y * TH_H - info['ybar']) < 3
    lines = la.report_lines(res, None, 'led')
    assert any('STAMP OFFSET' in x and 'EARLIER' in x for x in lines) and any('sharper' in x for x in lines)


def test_led_old_windows_miss_early_stamps():
    """WHY the guard: with the old windows (guard 0: a picture stamped before the switch counts as 'before') the
    same early-stamp data reads ~0 ms -- a wrong result that looks fine. Documents the bug found on 2 Dec."""
    s, r, c, d, f, exp, _ = synth_led(bias=0.002, seed=11)
    old = la.analyze(s, r, c, d, f, None, min_jump=12.0, **dict(LED_OPTS, guard=0.0))
    print(f'    guard 0: offset {old["offset"] * 1000:.1f} ms (true {exp * 1000:.1f}) -> wrong by '
          f'{(old["offset"] - exp) * 1000:.1f} ms')
    assert abs(old['offset'] - exp) > 0.004


def test_led_late_stamps():
    """Stamps 40 ms LATE (a slower path): found as well -- the guard does not break the old case."""
    s, r, c, d, f, exp, _ = synth_led(bias=0.040, seed=12)
    res = la.analyze(s, r, c, d, f, None, min_jump=12.0, **LED_OPTS)
    print(f'    late stamps: offset {res["offset"] * 1000:.1f} ms, sharp {res["sharp"] * 1000:.2f} ms, expected '
          f'{exp * 1000:.2f} ms')
    assert abs(res['offset'] - exp) < 0.0035 and abs(res['sharp'] - exp) < 0.001


def test_led_hand_held():
    """A shaky hand (wobble ~1.5 px, drift 10 px = 2 cells) and 6 sudden jerks: the LED is followed switch by switch;
    the result stays right."""
    s, r, c, d, f, exp, _ = synth_led(bias=0.002, shake=0.7, drift=10.0, shakes=(10, 30, 50, 70, 90, 110), seed=13)
    res = la.analyze(s, r, c, d, f, None, min_jump=12.0, **LED_OPTS)
    print(f'    hand-held: offset {res["offset"] * 1000:.1f} ms, sharp {res["sharp"] * 1000:.2f} ms '
          f'({res["sharp_n"]} agree), expected {exp * 1000:.2f}; seen {res["seen"]}, far off {res["far_off"]}; '
          f'LED moved sd {res["led_pos"][2] * 100:.1f} / {res["led_pos"][3] * 100:.1f} %')
    assert res['seen'] >= 105
    assert abs(res['offset'] - exp) < 0.0035 and abs(res['sharp'] - exp) < 0.0015


def test_led_sweeping_hand():
    """The hand sweeps the camera +- 8 px (1.6 cells) back and forth every second: the LED slides out of the cells
    it lit a moment ago. The margin around the spot keeps its total light: every switch counted, the result right.
    (Without the margin 5 switches go far off and the median is ~6 ms wrong.)"""
    s, r, c, d, f, exp, _ = synth_led(bias=0.002, sweep=8.0, seed=21)
    res = la.analyze(s, r, c, d, f, None, min_jump=12.0, **LED_OPTS)
    print(f'    sweeping hand: offset {res["offset"] * 1000:.1f} ms, sharp {res["sharp"] * 1000:.2f} ms, expected '
          f'{exp * 1000:.2f}; seen {res["seen"]}, far off {res["far_off"]}')
    assert res['seen'] == 120 and res['far_off'] == 0
    assert abs(res['offset'] - exp) < 0.0035 and abs(res['sharp'] - exp) < 0.001


def test_led_over_bright():
    """A very bright LED (5 x over the top) and 8 ms exposure: the clipped spot shows a switch to ON early and to OFF
    late (here ~5 ms apart). Each direction is estimated on its own and the two averaged: right again. (Both mixed
    in one estimate land > 1 ms off.)"""
    s, r, c, d, f, exp, _ = synth_led(bias=0.002, amp=3000.0, exposure=0.008, seed=32)
    res = la.analyze(s, r, c, d, f, None, min_jump=12.0, **LED_OPTS)
    on, off = res['sharp_parts']['on'][0], res['sharp_parts']['off'][0]
    rows = res['rows']
    seen = ~np.isnan(rows[:, 2])
    idx, tt = rows[seen, 5].astype(int), rows[seen, 0]
    st = np.sort(s)
    mixed = la.sharp_offset(st[idx - 1] - tt, st[idx] - tt, res['offset'])[0]
    print(f'    over-bright: ON {on * 1000:.2f} ms, OFF {off * 1000:.2f} ms -> mean {res["sharp"] * 1000:.2f} ms; mixed '
          f'{mixed * 1000:.2f} ms; expected {exp * 1000:.2f} ms')
    assert off - on > 0.003
    assert abs(res['sharp'] - exp) < 0.0008 and abs(mixed - exp) > 0.001
    assert any('= the mean of LED turning ON' in x for x in la.report_lines(res, None, 'led'))


def test_led_inverted():
    """The Pi 5's green LED lights when 0 is written (2 Dec: the first real run saw 'nothing' because the analysis
    looked for the spot getting brighter after a written 1). polarity 'auto' reads it from the pictures (a vote);
    'normal' reproduces the failure: here it even 'sees' half the switches -- the hand's wobble at the bright spot's
    edge -- and reads ~-96 ms: garbage that looks consistent."""
    s, r, c, d, f, exp, _ = synth_led(bias=0.002, seed=16)
    written = [(t, 1 - lev) for t, lev in f]          # what led_flash wrote: 0 = lit
    res = la.analyze(s, r, c, d, written, None, min_jump=12.0, **dict(LED_OPTS, polarity='auto'))
    wrong = la.analyze(s, r, c, d, written, None, min_jump=12.0, **dict(LED_OPTS, polarity='normal'))
    print(f'    inverted LED: auto -> {res["polarity"]}, seen {res["seen"]}, sharp {res["sharp"] * 1000:.2f} ms '
          f'(expected {exp * 1000:.2f}); assuming 1 = lit: seen {wrong["seen"]}, offset {wrong["offset"] * 1000:.1f} ms')
    assert res['polarity'] == 'inverted' and res['seen'] >= 115 and abs(res['sharp'] - exp) < 0.001
    assert wrong['seen'] < 30 or abs(wrong['offset'] - exp) > 0.02
    assert any('written 0' in x for x in la.report_lines(res, None, 'led'))
    normal = la.analyze(s, r, c, d, f, None, min_jump=12.0, **dict(LED_OPTS, polarity='auto'))
    assert normal['polarity'] == 'normal' and normal['seen'] >= 115


def test_led_missing_pictures():
    """The camera loses the very picture that would first show 8 switches (+ 1 % at random): those switches are not
    counted (gap check) -- else they would read one frame late. The median frame interval stays exact; the old mean
    is biased by the losses."""
    lost = (3, 17, 29, 41, 55, 68, 80, 99)
    s, r, c, d, f, exp, info = synth_led(bias=0.002, drop_first=lost, drop_rate=0.01, seed=14)
    res = la.analyze(s, r, c, d, f, None, min_jump=12.0, **LED_OPTS)
    mean_T = la.analyze(s, r, c, d, f, None, min_jump=12.0, **dict(LED_OPTS, interval='mean'))['frame_interval']
    rows = res['rows']
    print(f'    missing pictures: {info["lost"]} lost, gaps {res["gaps"]}, offset {res["offset"] * 1000:.1f} ms, '
          f'sharp {res["sharp"] * 1000:.2f} (expected {exp * 1000:.2f}); T median {res["frame_interval"] * 1000:.3f} '
          f'mean {mean_T * 1000:.3f} ms (true {info["T"] * 1000:.3f})')
    assert all(np.isnan(rows[k, 2]) for k in lost)
    assert res['gaps'] >= len(lost)
    assert abs(res['frame_interval'] - info['T']) < 1e-4 and mean_T > info['T'] * 1.005
    assert abs(res['offset'] - exp) < 0.0035 and abs(res['sharp'] - exp) < 0.001


def test_led_folder_analysis(tmp_path=None):
    """latency_probe --analyze on a folder written like led_probe does (mode 'led', one switch marked unusable):
    no clock mapping, the LED options, the unusable switch left out, report + plot written."""
    import csv
    import json
    import tempfile
    from sensor_fusion import latency_probe as lp
    folder = str(tmp_path) if tmp_path is not None else tempfile.mkdtemp()
    s, r, c, d, f, exp, _ = synth_led(bias=0.002, n_flips=60, seed=15)
    np.savez_compressed(os.path.join(folder, 'frames.npz'), stamps=s, recv=r, cells=c.astype(np.float16), dup=d)
    with open(os.path.join(folder, 'flips.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'level', 't_flasher', 't_arrival', 't_switch', 'measured', 'window_ms', 'ok'])
        for k, (t, lev) in enumerate(f):
            ok = 0 if k == 7 else 1
            w.writerow([k, lev, f'{t:.6f}', f'{t:.6f}', f'{t:.6f}', ok, '2.500' if not ok else '0.010', ok])
    with open(os.path.join(folder, 'detections.csv'), 'w', newline='') as fh:
        csv.writer(fh).writerow(['stamp', 'received', 'latency_ms'])
    with open(os.path.join(folder, 'meta.json'), 'w') as fh:
        json.dump(dict(reason='done', mode='led', note='synthetic', measure_from=0, measure_to=len(f), max_delay_s=0.3,
                       min_jump=12.0, pre_s=0.25, guard_s=0.1, follow=True, interval='median', gap_check=True), fh)
    code = lp.analyze_folder(folder)
    report = open(os.path.join(folder, 'report.txt')).read()
    print('    ' + '\n    '.join(report.splitlines()[2:]))
    assert code == 0
    assert 'nothing to convert' in report and '1 unusable' in report and 'of 59' in report
    assert 'STAMP OFFSET' in report and 'sharper estimate' in report and 'the LED was at' in report
    try:
        import matplotlib  # noqa: F401
        assert os.path.exists(os.path.join(folder, 'latency.png'))
    except ImportError:
        pass


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    n_fail = 0
    for t in tests:
        try:
            t()
            print(f'PASS {t.__name__}')
        except Exception:
            n_fail += 1
            print(f'FAIL {t.__name__}')
            traceback.print_exc()
    print(f'RESULT {len(tests) - n_fail} passed, {n_fail} failed, 0 skipped')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
