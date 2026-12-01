"""Planner bot: simulates the bird's next second and picks the tap timing that stays
inside the gaps.

Every frame it reads the bird and the next two pillars from the screen, then tries
1024 tap patterns (tap / don't tap in each 0.1 s slot for the next second) with a
physics model fitted from your crash logs, throws out every pattern that hits a pipe,
and taps now only if the best surviving pattern starts with a tap.

The older rule-based bot is kept in bot_rules.py (and bot_tuned.py).

Usage:
  python bot.py            # tap = mouse click in the game area
  python bot.py --key      # tap = Space key instead
  python bot.py --debug    # also save the frames before each crash to debug/
  python bot.py --same     # reuse the last game area instead of pointing again
  python bot.py --test IMG # just run detection on a screenshot and print the result
"""
import collections
import json
import os
import sys
import time

import numpy as np
import pyautogui

from bot_rules import BIRD_HEIGHT, GROUND_TOP, HAIR_PAD, HUD_BOTTOM, masks, pick_region

# Physics, fitted from 35 logged flaps (screen-heights and seconds; ~5 px error)
GRAVITY = 1.50        # downward acceleration, heights / s^2
FLAP_SPEED = 0.53     # upward speed right after a flap, heights / s
TAP_DELAY = 0.11      # tap -> flap actually happening
PIPE_SPEED0 = 0.23    # starting guess for pipe scroll speed (heights / s); measured live

# Planner
HORIZON = 1.0         # seconds to look ahead
STEP = 1 / 60         # simulation step
SAFETY = 0.015        # keep this far (heights) from the bottom pipe in the simulation
TOP_SAFETY = 0.035    # room under the top pipe (~11 px): the white hair + the lip's dark outline
STEP_SAFETY = 0.25    # + this much extra per unit of height difference between the two gaps
TOP_SAFETY_MAX = 0.07 # never more than this (~22 px)
LIP = 0.012           # pipe lips stick out this far (heights) beyond the pipe body
TAP_GAP = 0.2         # never tap again this soon (the bird is still rising; flaps would stack)

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True
REGION_FILE = "region.json"


def detect(frame):
    """Bird box, bird horizontal span, and up to 2 pillars (start, end, gap_top, gap_bot)."""
    H, W = frame.shape[:2]
    hud, ground = int(H * HUD_BOTTOM), int(H * GROUND_TOP)
    skin, green = masks(frame)
    ys, xs = np.nonzero(skin[hud:ground, : W // 2])
    if len(ys) < 6:
        return None
    keep = np.abs(ys - np.median(ys)) < H * 0.08
    ys, xs = ys[keep] + hud, xs[keep]
    bird_top = int(ys.min() - H * HAIR_PAD)
    d = dict(bird_top=bird_top, bird_bot=int(bird_top + H * BIRD_HEIGHT),
             bird_left=int(xs.min() - H * 0.05), bird_right=int(xs.max() + H * 0.03),
             ground=ground, pipes=[])
    cols = np.nonzero(green[hud:ground].mean(axis=0) > 0.30)[0]
    cols = cols[cols >= d["bird_left"] - H * 0.02]
    for run in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)[:2]:
        if len(run) == 0 or run[-1] - run[0] < 4:
            continue
        start, end = int(run[0]), int(run[-1])
        q = (end - start) // 4
        solid = green[:ground, start + q:end - q + 1].mean(axis=1) > 0.5
        solid[:hud] = True
        open_rows = np.nonzero(~solid)[0]
        if len(open_rows) == 0:
            continue
        gap = max(np.split(open_rows, np.nonzero(np.diff(open_rows) > 1)[0] + 1), key=len)
        d["pipes"].append(dict(start=start, end=end, top=int(gap[0]), bot=int(gap[-1])))
    return d


# Tap patterns. The next tap is timed to the exact frame (any frame in the next 0.3 s,
# or none); after that, taps are planned on a 0.1 s grid (any on/off combination) so the
# plan can still handle the following pillar. Row = pattern, column = step; True = tap.
N_STEPS = int(round(HORIZON / STEP))
FINE = int(round(0.3 / STEP))                       # frame-accurate window
GRID = [int(round((0.3 + 0.1 * k) / STEP)) for k in range(7)]   # 0.3, 0.4 ... 0.9 s
_rows = []
for first in list(range(FINE)) + [None]:
    for bits in range(2 ** len(GRID)):
        r = np.zeros(N_STEPS, bool)
        if first is not None:
            r[first] = True
        for k, st in enumerate(GRID):
            if bits >> k & 1:
                r[st] = True
        _rows.append(r)
PATTERNS = np.array(_rows)


def bird_speed(samples, H, flap_time):
    """Speed now (px/s), from a fit of the recent positions to the known gravity curve
    (much less noisy than a straight line through 1-3 px moves). Only uses samples
    after the last flap, since a flap resets the speed."""
    pts = [(t, y) for t, y in samples if flap_time is None or t >= flap_time]
    if len(pts) < 3:
        return None
    ts, ys = np.array(pts).T
    ts = ts - ts[-1]
    g = GRAVITY * H
    # y - g t^2 / 2 = a + v t  ->  straight-line fit gives v at t = 0 (now)
    return float(np.polyfit(ts, ys - 0.5 * g * ts ** 2, 1)[0])


def plan(d, v, H, pipe_speed, pending=None):
    """Return (tap_now, info). v = bird speed in px/s (down = +); pending = seconds until a
    tap that was already sent takes effect (or None)."""
    g, vf = GRAVITY * H, FLAP_SPEED * H
    n = len(PATTERNS)
    y = np.full(n, float(d["bird_top"]))
    vel = np.full(n, float(v))
    bird_h = d["bird_bot"] - d["bird_top"]
    pad, lip = SAFETY * H, LIP * H
    # big height jump between the two pillars -> the bird swings harder -> more room on top
    if len(d["pipes"]) > 1:
        step = abs((d["pipes"][0]["top"] + d["pipes"][0]["bot"]) - (d["pipes"][1]["top"] + d["pipes"][1]["bot"])) / 2
    else:
        step = 0.0
    top_pad = min(TOP_SAFETY * H + STEP_SAFETY * step, TOP_SAFETY_MAX * H)
    hard = np.zeros(n)               # deepest overlap with a real pipe / the ground (crash)
    soft = np.zeros(n)               # deepest dip into the safety room (allowed if needed)
    crash_t = np.full(n, np.inf)
    cost = np.zeros(n)
    steps = N_STEPS
    delay = int(round(TAP_DELAY / STEP))
    pend_step = None if pending is None else int(round(pending / STEP))
    for s in range(steps):
        tau = s * STEP
        if pend_step is not None and s == pend_step:
            vel[:] = -vf
        if s >= delay:
            vel[PATTERNS[:, s - delay]] = -vf
        vel += g * STEP
        y += vel * STEP
        top, bot = y, y + bird_h
        h = np.maximum(bot - d["ground"], 0)
        sft = np.zeros(n)
        target = None
        for p in d["pipes"]:
            x0, x1 = p["start"] - pipe_speed * tau - lip, p["end"] - pipe_speed * tau + lip
            if x1 < d["bird_left"]:
                continue  # already passed
            if target is None:
                target = (p["top"] + p["bot"]) / 2  # aim for the nearest gap not yet passed
            if x0 <= d["bird_right"]:
                h = np.maximum(h, np.maximum(p["top"] - top, bot - p["bot"]))
                sft = np.maximum(sft, np.maximum(p["top"] + top_pad - top, bot - (p["bot"] - pad)))
        crash_t[(h > 0) & np.isinf(crash_t)] = tau
        hard = np.maximum(hard, h)
        soft = np.maximum(soft, sft)
        if target is not None:
            cost += ((top + bot) / 2 - target) ** 2 * STEP
    taps = PATTERNS.sum(axis=1)
    # 1) never pick a pattern that hits a pipe if any pattern avoids it; 2) among those,
    # use as little of the safety room as possible (it shrinks gracefully in tight spots
    # instead of the planner giving up); 3) then stay near gap centres with few taps.
    # If every pattern crashes, pick the shallowest, latest crash.
    crashed = hard > 0
    score = np.where(crashed, 1e12 + hard * 1e9 - np.where(np.isinf(crash_t), 0, crash_t) * 1e8,
                     soft * 1e5 + cost + taps * 0.1)
    best = int(np.argmin(score))
    return bool(PATTERNS[best, 0]), dict(survivors=int((soft <= 0).sum()), safe=int((~crashed).sum()),
                                         best_taps=int(taps[best]))


def run(use_key, debug, same):
    import mss
    if same and os.path.exists(REGION_FILE):
        region = json.load(open(REGION_FILE))
        print("Reusing the last game area (--same).")
    else:
        if same:
            print("No saved game area yet - pick it once.")
        region = pick_region()
        json.dump(region, open(REGION_FILE, "w"))
    cx, cy = region["left"] + region["width"] // 2, region["top"] + region["height"] // 2
    print(f"Watching {region}. Starting in 2 s - Ctrl+C to stop.")
    time.sleep(2)
    history = collections.deque(maxlen=90)
    dumps = len(os.listdir("debug")) if os.path.isdir("debug") else 0
    still, saved = 0, False
    samples = collections.deque(maxlen=10)
    prev_pipes, pipe_speed = None, None
    last_tap, frames, fps_t, last_y = 0.0, 0, time.time(), None
    with mss.MSS() as sct:
        while True:
            t = time.time()
            frame = np.array(sct.grab(region))[::2, ::2, [2, 1, 0]]
            H = frame.shape[0]
            if pipe_speed is None:
                pipe_speed = PIPE_SPEED0 * H
            frames += 1
            if t - fps_t > 3:
                print(f"{frames / (t - fps_t):.0f} frames/s, pipe speed {pipe_speed / H:.2f} heights/s")
                frames, fps_t = 0, t
            d = detect(frame)
            if d is None:
                last_y = None
                samples.clear()
                continue
            # crash detection (debug): the game freezes on death
            if last_y is not None and abs(d["bird_top"] - last_y) <= 1:
                still += 1
            else:
                still, saved = 0, False
            last_y = d["bird_top"]
            if debug and still == 20 and not saved and len(history) > 30:
                dumps += 1
                save_history(list(history)[:-20], f"debug/run{dumps}")
                saved = True
                history.clear()
            # pipe speed: follow the right edge of the nearest pillar between frames
            if prev_pipes and prev_pipes[1] and d["pipes"]:
                dt = t - prev_pipes[0]
                now_end = d["pipes"][0]["end"]
                dx = min((p["end"] for p in prev_pipes[1]), key=lambda e: abs(e - now_end)) - now_end
                if dt > 0 and 0 < dx < H * 0.05:
                    pipe_speed = 0.9 * pipe_speed + 0.1 * dx / dt
            prev_pipes = (t, d["pipes"])
            # bird speed: line fit over the last few frames
            samples.append((t, d["bird_top"]))
            flap_time = last_tap + TAP_DELAY if t - last_tap > TAP_DELAY else None
            if flap_time is not None and t - flap_time < 0.15:
                # just flapped: too few clean samples, and the exact flap moment varies,
                # so use the physics model for the speed
                v = -FLAP_SPEED * H + GRAVITY * H * (t - flap_time)
            else:
                est = bird_speed(samples, H, None if flap_time is None else flap_time + 0.03)
                v = est if est is not None else 0.0
            pending = TAP_DELAY - (t - last_tap) if t - last_tap < TAP_DELAY else None
            tap, info = plan(d, v, H, pipe_speed, pending)
            tap = tap and t - last_tap > TAP_GAP
            if tap:
                if use_key:
                    pyautogui.press("space")
                else:
                    pyautogui.click(cx, cy)
                last_tap = t
            if debug:
                history.append((frame, d, v, tap, t, info, pipe_speed))


def save_history(history, folder):
    from PIL import Image, ImageDraw
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/log.txt", "w") as log:
        for i, (frame, d, v, tap, t, info, ps) in enumerate(history):
            gaps = " ".join(f"[{p['start']}-{p['end']} gap {p['top']}-{p['bot']}]" for p in d["pipes"])
            log.write(f"{i:02d} t={t - history[0][4]:.3f} top={d['bird_top']} bot={d['bird_bot']} "
                      f"v={v:+.0f}px/s pipes={gaps} speed={ps:.0f} survivors={info["survivors"]} no_crash={info["safe"]} "
                      f"{'TAP' if tap else ''}\n")
            img = Image.fromarray(frame)
            dr = ImageDraw.Draw(img)
            for p in d["pipes"]:
                dr.line([(p["start"], p["top"]), (p["end"], p["top"])], fill="blue", width=2)
                dr.line([(p["start"], p["bot"]), (p["end"], p["bot"])], fill="blue", width=2)
            dr.rectangle([d["bird_left"], d["bird_top"], d["bird_right"], d["bird_bot"]], outline="red", width=2)
            dr.text((5, 5), f"{'TAP ' if tap else ''}ok={info['survivors']}", fill="red")
            img.save(f"{folder}/{i:02d}.png")
    print(f"crash! saved {len(history)} frames to {folder}/")


def test(path):
    from PIL import Image
    frame = np.array(Image.open(path).convert("RGB"))
    d = detect(frame)
    print(d)
    if d:
        H = frame.shape[0]
        t0 = time.time()
        tap, info = plan(d, 0.0, H, PIPE_SPEED0 * H)
        print("tap now?", tap, info, f"plan took {1000 * (time.time() - t0):.1f} ms")


if __name__ == "__main__":
    try:
        if "--test" in sys.argv:
            test(sys.argv[sys.argv.index("--test") + 1])
        else:
            run("--key" in sys.argv, "--debug" in sys.argv,
                "--same" in sys.argv or "-same" in sys.argv)
    except KeyboardInterrupt:
        pass
