"""Screen-reading bot for a flappy-style game with green pipes and an orange/cream bird.

It only looks at pixels: each frame it finds the bird by its orange colors and the
pipes by their green, then taps when the bird drops too low in the next gap.

Usage:
  python bot.py            # tap = mouse click in the game area
  python bot.py --key      # tap = Space key instead
  python bot.py --debug    # also save the last frames before each crash to debug/
  python bot.py --test IMG # just run detection on a screenshot and print the result

On start it asks you to point at the game's top-left and bottom-right corners.
macOS: give your terminal Screen Recording + Accessibility permission
(System Settings > Privacy & Security). Ctrl+C or mouse into a screen corner to stop.
"""
import sys
import time

import numpy as np
import pyautogui

# Layout as fractions of the game area's height
HUD_BOTTOM = 0.12   # score badge / avatar live above this
GROUND_TOP = 0.89   # sandy ground starts here
MARGIN = 0.035      # keep the bird's bottom this far above the gap's bottom edge
MIN_GAP_TO_TOP = 0.015
HAIR_PAD = 0.02         # hair above the face (raise if it still clips top pipes)
BODY_BELOW_FACE = 0.07  # body + feet below the face

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


def masks(frame):
    f = frame[..., :3].astype(np.int16)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    # peach skin of the bird's face - nothing else on screen (clouds, sun, sky) has it
    skin = (R > 235) & (G > 150) & (G < 205) & (B > 85) & (B < 130)
    green = (G - B > 35) & (G > R + 15)
    return skin, green


def detect(frame):
    """frame: RGB array of the game area. Returns dict with bird top/bottom and the
    gap edges of the nearest pipe ahead (all in pixels), or None if no bird."""
    H, W = frame.shape[:2]
    hud, ground = int(H * HUD_BOTTOM), int(H * GROUND_TOP)
    skin, green = masks(frame)

    # bird: the face's skin pixels in the left half of the play area
    bird = skin[hud:ground, : W // 2]
    ys, xs = np.nonzero(bird)
    if len(ys) < 6:
        return None
    # ignore stray specks: keep rows/cols near the median
    cy = np.median(ys)
    keep = np.abs(ys - cy) < H * 0.08
    ys, xs = ys[keep] + hud, xs[keep]
    face_top, face_bot = ys.min(), ys.max()
    # face -> whole bird: a few pixels on top for the white hair, more below for body + feet
    bird_top = int(face_top - H * HAIR_PAD)
    bird_bot = int(face_bot + H * BODY_BELOW_FACE)
    bird_left = int(xs.min() - H * 0.035)
    bird_right = int(xs.max() + H * 0.01)

    # pipes: columns that are mostly green over the play area (trees/hills aren't)
    frac = green[hud:ground].mean(axis=0)
    cols = np.nonzero(frac > 0.30)[0]
    cols = cols[cols > bird_left - W * 0.02]
    if len(cols) == 0:
        mid = (hud + ground) / 2
        return dict(bird_top=bird_top, bird_bot=bird_bot, gap_top=mid - H * .15, gap_bot=mid + H * .15)
    # split into pipes (contiguous column runs), nearest first; read each one's gap
    pipes = []
    for run in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)[:2]:
        start, end = run[0], run[-1]
        if end - start < 4:
            continue
        centre = slice(start + (end - start) // 4, end - (end - start) // 4 + 1)
        solid = green[:ground, centre].mean(axis=1) > 0.5
        solid[:hud] = True  # treat HUD strip as pipe so the gap can't extend into it
        open_rows = np.nonzero(~solid)[0]
        if len(open_rows) == 0:
            continue
        runs = np.split(open_rows, np.nonzero(np.diff(open_rows) > 1)[0] + 1)
        gap = max(runs, key=len)
        pipes.append((start, gap[0], gap[-1]))
    if not pipes:
        return None
    _, gap_top, gap_bot = pipes[0]
    # next gap, if we're already inside the current pipe and the next one is visible
    next_bot = pipes[1][2] if len(pipes) > 1 and pipes[0][0] <= bird_right else None
    return dict(bird_top=bird_top, bird_bot=bird_bot, gap_top=gap_top, gap_bot=gap_bot,
                next_bot=next_bot)


TAP_GAP = 0.15  # minimum seconds between two taps (stops double-taps)
SPEED_WINDOW = 0.10  # seconds of history used to measure the bird's speed
LATENCY = 0.18  # seconds between a screen grab and the game reacting to our tap


def should_tap(d, v, H, jump):
    """v = bird speed in screen-heights per second (positive = falling).
    jump = how far (in pixels) one flap lifts the bird, learned while playing."""
    fall = v * H * LATENCY           # how far it drops before the flap kicks in
    predicted_bot = d["bird_bot"] + fall
    if predicted_bot > d["gap_bot"] - H * MARGIN / 2 and v > 0:
        return True   # falling toward the real bottom pipe: must flap
    if v < -0.05:
        return False  # still rising from the last flap
    # never flap if that flap would carry the bird into the top pipe
    # (it keeps falling for LATENCY before the flap lifts it, so count that drop)
    if d["bird_top"] + max(fall, 0) - jump < d["gap_top"] + H * MIN_GAP_TO_TOP:
        return False
    floor = d["gap_bot"] - H * MARGIN
    # Rising is slow, falling fast: if the next gap is higher, aim for it early - but
    # only as high as still leaves room for a full flap below the current ceiling.
    if d.get("next_bot") is not None:
        lowest_safe = d["gap_top"] + (d["bird_bot"] - d["bird_top"]) + jump + H * MIN_GAP_TO_TOP
        floor = min(floor, max(d["next_bot"] - H * MARGIN, lowest_safe))
    return predicted_bot > floor


def pick_region():
    input("Point the mouse at the game's TOP-LEFT corner (include the score badge) and press Enter")
    x0, y0 = pyautogui.position()
    input("Now the BOTTOM-RIGHT corner (include the sandy ground) and press Enter")
    x1, y1 = pyautogui.position()
    return {"left": int(x0), "top": int(y0), "width": int(x1 - x0), "height": int(y1 - y0)}


def run(use_key, debug):
    import collections, os
    import mss
    region = pick_region()
    cx, cy = region["left"] + region["width"] // 2, region["top"] + region["height"] // 2
    print(f"Watching {region}. Starting in 2 s - Ctrl+C to stop.")
    time.sleep(2)
    history = collections.deque(maxlen=90)
    dumps = len(os.listdir('debug')) if os.path.isdir('debug') else 0
    still, saved = 0, False
    with mss.MSS() as sct:
        last_y = None
        samples = collections.deque()  # (time, bird centre) for a smoothed speed
        last_tap, frames, fps_t = 0.0, 0, time.time()
        jump, tap_y, peak = None, None, None
        while True:
            t = time.time()
            frame = np.array(sct.grab(region))[::2, ::2, [2, 1, 0]]  # half-res is plenty
            H = frame.shape[0]
            frames += 1
            if t - fps_t > 3:
                print(f"{frames / (t - fps_t):.0f} frames/s")
                frames, fps_t = 0, t
            d = detect(frame)
            if d is None:
                last_y = None
                continue
            # crash detection: on death the game freezes, so the bird stops moving entirely
            if last_y is not None and abs(d["bird_top"] - last_y) <= 1:
                still += 1
            else:
                still, saved = 0, False
            if debug and still == 20 and not saved and len(history) > 30:
                dumps += 1
                save_history(list(history)[:-20], f"debug/run{dumps}")
                saved = True
                history.clear()
            last_y = d["bird_top"]
            # speed = slope of a line fit through the last ~0.1 s of positions; a single
            # frame moves only 1-3 px, so frame-to-frame speed is mostly noise
            samples.append((t, (d["bird_top"] + d["bird_bot"]) / 2))
            while samples and t - samples[0][0] > SPEED_WINDOW:
                samples.popleft()
            if len(samples) >= 3:
                ts, ys = np.array(samples).T
                v = float(np.polyfit(ts - ts[0], ys, 1)[0]) / H
            else:
                v = 0.0
            if jump is None:
                jump = 0.08 * H
            # learn flap height: from the tap to the top of the climb (when it starts falling)
            flapping = False
            if tap_y is not None:
                peak = min(peak, d["bird_top"])
                if t - last_tap > LATENCY and v > 0.05:
                    if tap_y - peak > 2:
                        jump = 0.7 * jump + 0.3 * (tap_y - peak)
                    tap_y = None
                else:
                    flapping = True
            tap = (should_tap(d, v, H, jump) and t - last_tap > TAP_GAP
                   and (not flapping or d["bird_bot"] + v * H * LATENCY > d["gap_bot"] - H * MARGIN / 2))
            if tap:
                if use_key:
                    pyautogui.press("space")
                else:
                    pyautogui.click(cx, cy)
                last_tap = t
                tap_y = peak = d["bird_top"]
            if debug:
                history.append((frame, d, v, tap, jump, t))


def save_history(history, folder):
    """Save the frames before a crash, with the bot's view drawn on, plus a log of numbers."""
    import os
    from PIL import Image, ImageDraw
    os.makedirs(folder, exist_ok=True)
    log = open(f"{folder}/log.txt", "w")
    for i, (frame, d, v, tap, jump, t) in enumerate(history):
        log.write(f"{i:02d} t={t - history[0][5]:.3f} top={d['bird_top']} bot={d['bird_bot']} "
                  f"gap={d['gap_top']}-{d['gap_bot']} next_bot={d['next_bot']} v={v:+.2f} "
                  f"jump={jump:.1f} {'TAP' if tap else ''}\n")
        img = Image.fromarray(frame)
        dr = ImageDraw.Draw(img)
        w = img.width
        dr.line([(0, d["gap_top"]), (w, d["gap_top"])], fill="blue", width=2)
        dr.line([(0, d["gap_bot"]), (w, d["gap_bot"])], fill="blue", width=2)
        if d["next_bot"] is not None:
            dr.line([(w // 2, d["next_bot"]), (w, d["next_bot"])], fill="purple", width=1)
        dr.rectangle([0, d["bird_top"], w // 2, d["bird_bot"]], outline="red", width=2)
        dr.text((5, 5), f"v={v:+.2f} {'TAP' if tap else ''}", fill="red")
        img.save(f"{folder}/{i:02d}.png")
    log.close()
    print(f"crash! saved {len(history)} frames to {folder}/")


def test(path):
    from PIL import Image
    frame = np.array(Image.open(path).convert("RGB"))
    d = detect(frame)
    print(d)
    if d:
        print("tap now?", should_tap(d, 0, frame.shape[0], 0.08 * frame.shape[0]))


if __name__ == "__main__":
    try:
        if "--test" in sys.argv:
            test(sys.argv[sys.argv.index("--test") + 1])
        else:
            run("--key" in sys.argv, "--debug" in sys.argv)
    except KeyboardInterrupt:
        pass
