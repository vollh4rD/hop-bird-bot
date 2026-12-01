# hop-bird-bot

An autonomous, chromatically perspicacious, kinematically prescient automaton that plays a flappy-style game by looking at the screen, just as a person would. It never reads the game's memory; it infers everything from pixels.

## Epistemology: how it perceives

The bot is purely phenomenological: everything it knows comes from screen captures (`mss`), taken about 55 times a second.

- **Avian localisation.** The bird is found by the peach skin of its face, a chromatic signature that the clouds, sky and sun never produce. The forehead is the most reliable anchor, so the whole bird is measured from there: a small margin above for the white hair, and a fixed height below for the body and feet.
- **Columnar segmentation.** A column counts as a pillar when it is mostly green across the play area. That rejects the green hills and trees in the background, whose greenery is only intermittent. Each pillar's gap is the longest unbroken run of open rows down its middle.
- **Pipe speed, measured live.** The bot follows a pillar's edge from frame to frame and keeps a running estimate of how fast the pipes are moving, so it keeps up as the game speeds up.

## Ontology of motion: the physics model

From logged flaps, I fitted a ballistic model of the bird's flight (residual error about 5 px):

| Quantity | Value (in screen-heights) |
|---|---|
| Gravitational acceleration | 1.50 / s² |
| Post-flap upward velocity | 0.53 / s |
| Tap-to-flap delay | 0.11 s |

The bird's current speed is estimated by fitting its recent positions to this gravity curve, which is far steadier than differencing positions that only change by 1–3 px per frame. For the first 0.15 s after a flap, when the screen readings are unreliable, the model's prediction is used instead.

## Teleology: the planner

Each frame, the bot simulates the next second under 2,432 tap patterns. The next tap can fall on any single frame in the next 0.3 s, and later taps are planned on a coarser 0.1 s grid. The patterns are ranked by three criteria in strict priority (that is, lexicographically):

1. **Non-collision.** Never touch a pipe or the ground, if any pattern avoids it.
2. **Minimal encroachment on the safety margins.** Stay clear of a cushion under each top pipe (to protect the bird's hair) and a smaller one above each bottom pipe. The top cushion grows with the height difference between consecutive gaps. In tight spots the margins shrink gracefully, so the planner never gives up.
3. **Centring and economy.** Stay near the middle of the gap, with as few taps as possible.

It taps only if the winning pattern starts with a tap. Then it plans again on the next frame, which keeps correcting small errors as they appear (a technique called receding-horizon control).

## Running it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python bot.py            # first run: point at the game area's corners
.venv/bin/python bot.py --same     # later runs: reuse the saved game area
```

| Flag | Effect |
|---|---|
| `--same` | Reuse the game area saved in `region.json` |
| `--key` | Tap with the Space key instead of a mouse click |
| `--debug` | On each crash, save annotated frames and a numeric log to `debug/` |
| `--test IMG` | Run detection and planning once on a screenshot |

On macOS, the terminal needs **Screen Recording** and **Accessibility** permission (System Settings → Privacy & Security). To stop the bot, press Ctrl+C or move the mouse into a screen corner.

## Files

| File | Role |
|---|---|
| `bot.py` | The planner, i.e. the current bot |
| `bot_rules.py` | The earlier rule-based bot (aims for the gap centre, dips toward a lower next gap); `bot.py` also reuses its detection helpers |
| `bot_tuned.py` | An earlier, more cautious rule-based version, kept for comparison |
| `game.py` | Hop Bird, a minimal original Pygame game with flat colours, built as a first testbed |

## Disclaimer

This is for games you run yourself. Don't use it against other people's leaderboards.
