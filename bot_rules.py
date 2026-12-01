"""Screen-reading bot for a flappy-style game with green pipes and an orange/cream bird.

This is the simple version that scored 35: look at the nearest pipe only, predict
where the bird will be ~0.1 s ahead, and tap when it gets too low in the gap.
(The later, more cautious version is kept in bot_tuned.py.)

It finds the bird by its peach face skin (clouds don't match) and the pipes by green.

Usage:
  python bot.py            # tap = mouse click in the game area
  python bot.py --key      # tap = Space key instead
  python bot.py --debug    # also save the frames before each crash to debug/
  python bot.py --same     # reuse the last game area instead of pointing again
  python bot.py --test IMG # just run detection on a screenshot and print the result

On start it asks you to point at the game's top-left and bottom-right corners.
macOS: give your terminal Screen Recording + Accessibility permission
(System Settings > Privacy & Security). Ctrl+C or mouse into a screen corner to stop.
"""
import collections
import os
import sys
import time

import numpy as np
import pyautogui

# Layout as fractions of the game area's height
HUD_BOTTOM = 0.12       # score badge / avatar live above this
GROUND_TOP = 0.89       # sandy ground starts here
MARGIN = 0.035          # keep the bird's bottom this far above the gap's bottom edge
MIN_GAP_TO_TOP = 0.015  # don't tap if the bird's top is this close to the gap's top
HAIR_PAD = 0.015        # white hair above the forehead
BIRD_HEIGHT = 0.105     # whole bird, hair to feet (measured from your screenshots)
LATENCY = 0.10          # seconds ahead to predict the bird's position
TAP_GAP = 0.06          # minimum seconds between taps (fast)
FLAP_TIMEOUT = 0.15     # if a tap shows no lift after this long, allow another
FLAP_RISE = 0.13        # how high one flap lifts the bird (as a fraction of the area)
# The bird swings up and down by about one FLAP_RISE around the gap centre: it taps when
# it sinks FLAP_RISE/2 below the centre, so the flap carries it FLAP_RISE/2 above it.
CENTRE_OFFSET = FLAP_RISE / 2
DIP_MARGIN = 0.06         # extra room kept above the bottom pipe while dipping
DIP_AFTER = 0.5          # start sinking toward a lower next gap this far through a pipe

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


def masks(frame):
    f = frame[..., :3].astype(np.int16)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    skin = (R > 235) & (G > 150) & (G < 205) & (B > 85) & (B < 130)
    green = (G - B > 35) & (G > R + 15)
    return skin, green


def detect(frame):
    """frame: RGB array of the game area. Returns bird top/bottom and the gap edges of
    the nearest pipe ahead (pixels), or None if the bird isn't visible."""
    H, W = frame.shape[:2]
    hud, ground = int(H * HUD_BOTTOM), int(H * GROUND_TOP)
    skin, green = masks(frame)

    ys, xs = np.nonzero(skin[hud:ground, : W // 2])
    if len(ys) < 6:
        return None
    cy = np.median(ys)
    keep = np.abs(ys - cy) < H * 0.08
    ys, xs = ys[keep] + hud, xs[keep]
    # the forehead is always the top of the skin color (the wing can match it too, so
    # don't trust the bottom of the skin) - measure the bird down from the forehead
    bird_top = int(ys.min() - H * HAIR_PAD)
    bird_bot = int(bird_top + H * BIRD_HEIGHT)
    bird_left = int(xs.min() - H * 0.05)  # tail + wing + the pipe lip reach ~5% left of the face

    frac = green[hud:ground].mean(axis=0)
    cols = np.nonzero(frac > 0.30)[0]
    cols = cols[cols >= bird_left]  # drop a pipe as soon as the tail has cleared it
    if len(cols) == 0:
        mid = (hud + ground) / 2
        return dict(bird_top=bird_top, bird_bot=bird_bot, gap_top=int(mid - H * .15),
                    gap_bot=int(mid + H * .15), next_top=None, next_bot=None, progress=0.0)
    # split into pipes (contiguous column runs), nearest first, and read each gap
    pipes = []
    for run in np.split(cols, np.nonzero(np.diff(cols) > 1)[0] + 1)[:2]:
        start, end = run[0], run[-1]
        if end - start < 4:
            continue
        centre = slice(start + (end - start) // 4, end - (end - start) // 4 + 1)
        solid = green[:ground, centre].mean(axis=1) > 0.5
        solid[:hud] = True
        open_rows = np.nonzero(~solid)[0]
        if len(open_rows) == 0:
            continue
        runs = np.split(open_rows, np.nonzero(np.diff(open_rows) > 1)[0] + 1)
        gap = max(runs, key=len)
        pipes.append((start, int(gap[0]), int(gap[-1]), end))
    if not pipes:
        return None
    _, gap_top, gap_bot, _ = pipes[0]
    bird_right = int(xs.max() + H * 0.03)
    # the next gap matters once the bird has reached the current pipe
    has_next = len(pipes) > 1 and pipes[0][0] <= bird_right
    return dict(bird_top=bird_top, bird_bot=bird_bot, gap_top=gap_top, gap_bot=gap_bot,
                next_top=pipes[1][1] if has_next else None,
                next_bot=pipes[1][2] if has_next else None,
                # how far through the current pipe the bird is: 0 = entering, 1 = leaving
                progress=float(np.clip((bird_right - pipes[0][0]) / max(pipes[0][3] - pipes[0][0] + (bird_right - bird_left), 1), 0, 1)))


def target_centre(d, H):
    """Where the bird's centre should hover: the middle of the current gap - or, while
    passing a pipe with the next one in view, the next gap's middle, kept far enough
    inside the current gap that the swing can't touch either pipe."""
    centre = (d["gap_top"] + d["gap_bot"]) / 2
    if d.get("next_bot") is not None:
        half = (d["bird_bot"] - d["bird_top"]) / 2 + H * CENTRE_OFFSET
        lo, hi = d["gap_top"] + half, d["gap_bot"] - half
        nxt = (d["next_top"] + d["next_bot"]) / 2
        # only look ahead UPWARD: climbing is slow, but dropping is quick, so for a lower
        # next gap stay centred here until this pipe is cleared (no early dip)
        if nxt < centre and lo <= hi:
            centre = max(nxt, lo)
        elif nxt > centre and lo <= hi and d.get("progress", 0) > DIP_AFTER:
            # stop short of the lowest safe spot: the bird falls fast during a dip and
            # keeps dropping for ~0.1 s after the tap, so leave DIP_MARGIN of slack
            centre = max(centre, min(nxt, hi - H * DIP_MARGIN))
        # next gap LOWER (and often small): once the bird is past the middle of this
        # pipe, start sinking toward it - as low as this gap safely allows - so it
        # arrives low enough instead of having to drop at the last moment
    return centre


def should_tap(d, v, H):
    """v = bird speed in screen-heights per second (positive = falling).
    Tap when the bird (predicted a moment ahead) has sunk CENTRE_OFFSET below the target."""
    bird_centre = (d["bird_top"] + d["bird_bot"]) / 2 + v * H * LATENCY
    return v > -0.1 and bird_centre > target_centre(d, H) + H * CENTRE_OFFSET


def pick_region():
    input("Point the mouse at the game's TOP-LEFT corner (include the score badge) and press Enter")
    x0, y0 = pyautogui.position()
    input("Now the BOTTOM-RIGHT corner (include the sandy ground) and press Enter")
    x1, y1 = pyautogui.position()
    return {"left": int(x0), "top": int(y0), "width": int(x1 - x0), "height": int(y1 - y0)}


REGION_FILE = "region.json"


def run(use_key, debug, same):
    import json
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
    with mss.MSS() as sct:
        last_y = last_t = None
        last_tap, frames, fps_t = 0.0, 0, time.time()
        waiting = False
        while True:
            t = time.time()
            frame = np.array(sct.grab(region))[::2, ::2, [2, 1, 0]]
            H = frame.shape[0]
            frames += 1
            if t - fps_t > 3:
                print(f"{frames / (t - fps_t):.0f} frames/s")
                frames, fps_t = 0, t
            d = detect(frame)
            if d is None:
                last_y = None
                continue
            # crash detection (debug only): the game freezes on death
            if last_y is not None and abs(d["bird_top"] - last_y) <= 1:
                still += 1
            else:
                still, saved = 0, False
            if debug and still == 20 and not saved and len(history) > 30:
                dumps += 1
                save_history(list(history)[:-20], f"debug/run{dumps}")
                saved = True
                history.clear()
            v = 0.0 if last_y is None else (d["bird_top"] - last_y) / H / max(t - last_t, 1e-3)
            last_y, last_t = d["bird_top"], t
            # after a tap, wait until that flap has visibly started lifting the bird
            # (taps take ~0.1-0.13 s to land) - otherwise two flaps stack and overshoot
            if waiting and (v < -0.1 or t - last_tap > FLAP_TIMEOUT):
                waiting = False
            tap = not waiting and should_tap(d, v, H) and t - last_tap > TAP_GAP
            if tap:
                if use_key:
                    pyautogui.press("space")
                else:
                    pyautogui.click(cx, cy)
                last_tap = t
                waiting = True
            if debug:
                history.append((frame, d, v, tap, t))


def save_history(history, folder):
    """Save the frames before a crash, with the bot's view drawn on, plus a log of numbers."""
    from PIL import Image, ImageDraw
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/log.txt", "w") as log:
        for i, (frame, d, v, tap, t) in enumerate(history):
            log.write(f"{i:02d} t={t - history[0][4]:.3f} top={d['bird_top']} bot={d['bird_bot']} "
                      f"gap={d['gap_top']}-{d['gap_bot']} next={d.get('next_top')}-{d.get('next_bot')} v={v:+.2f} {'TAP' if tap else ''}\n")
            img = Image.fromarray(frame)
            dr = ImageDraw.Draw(img)
            w = img.width
            dr.line([(0, d["gap_top"]), (w, d["gap_top"])], fill="blue", width=2)
            dr.line([(0, d["gap_bot"]), (w, d["gap_bot"])], fill="blue", width=2)
            c = target_centre(d, img.height)
            dr.line([(0, c), (w, c)], fill="yellow", width=1)
            dr.rectangle([0, d["bird_top"], w // 2, d["bird_bot"]], outline="red", width=2)
            dr.text((5, 5), f"v={v:+.2f} {'TAP' if tap else ''}", fill="red")
            img.save(f"{folder}/{i:02d}.png")
    print(f"crash! saved {len(history)} frames to {folder}/")


def test(path):
    from PIL import Image
    frame = np.array(Image.open(path).convert("RGB"))
    d = detect(frame)
    print(d)
    if d:
        print("tap now?", should_tap(d, 0, frame.shape[0]))


if __name__ == "__main__":
    try:
        if "--test" in sys.argv:
            test(sys.argv[sys.argv.index("--test") + 1])
        else:
            run("--key" in sys.argv, "--debug" in sys.argv,
                "--same" in sys.argv or "-same" in sys.argv)
    except KeyboardInterrupt:
        pass
