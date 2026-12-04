#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Stdlib only, deterministic, no stdin/stdout use.
(The input/output directories are taken from MAKEFUN_INPUT_DIR and
MAKEFUN_OUTPUT_DIR when the sandbox sets them, else /input and /output.)

How it works
-------------
A game breaks out when its total visits reach 100,000 within 30 days, so
each eligible game (visits < 25,000) gets a projected 30-day total and the
ranking is by that projection:

1. Spike filter. A game whose daily visits jump more than ~2.8x in one day
   is a one-day spike that fades; in the 12 public practice weeks no
   breakout ever jumped that hard, so such games are dropped outright.
2. Sustained growth. On the nonzero days, fit log(daily) against day
   (least squares). The slope, shrunk slightly and capped, is the daily
   growth rate; the 30-day future is 30 * last-day level * exp(slope * 15)
   (the geometric-mean horizon). A recent-slope-vs-full-slope check
   penalises games whose growth is already decelerating.
3. Staying power. Favourites share (reference 6%) and session length
   (reference 15 min) scale the projection up or down, clamped so neither
   can dominate. New launches (4 or fewer nonzero days) have no usable
   slope, so they use a fixed prior growth rate and a quality discount
   when favourites share or session length is low.
4. Week type. The platform drift of the big games (visits >= 25,000)
   tells the week apart: viral weeks drift up, no-breakout weeks drift
   down. The pick count follows the week: viral 5-10, normal 3-7,
   no-breakout empty unless a candidate projects over 200,000. This
   matters because the score's denominator grows with the list length,
   so short lists on quiet weeks and empty lists on dead weeks.

Tuned on the 12 public practice snapshots (no game ids hardcoded).
"""
import json
import math
import os

TARGET_VISITS = 100000.0
ELIGIBLE_BELOW = 25000
HORIZON = 30.0
MID_HORIZON = 15.0

SPIKE_JUMP = 2.8          # one-day jump that marks a fading spike
LAUNCH_MAX_DAYS = 4       # nonzero days at or below this -> new launch
LAUNCH_GROWTH = 0.03      # prior daily growth rate for launches
LAUNCH_FAV_FLOOR = 0.045
LAUNCH_SESSION_FLOOR = 8.0
LAUNCH_WEAK_FACTOR = 0.5

SLOPE_SHRINK = 0.9
SLOPE_MAX = 0.25
SLOPE_MIN = -0.02
FAV_REF = 0.06
FAV_WEIGHT = 2.0
SESSION_REF = 15.0
SESSION_WEIGHT = 0.9
QUALITY_MAX = 1.5
QUALITY_MIN = 0.6
DECEL_WEIGHT = 1.0
DECEL_MAX = 1.6
DECEL_MIN = 0.5

VIRAL_DRIFT_BIG = 1.10
DEAD_DRIFT_BIG = 0.97
DEAD_DRIFT_ALL = 1.075
DEAD_EXTREME = 200000.0


def _slope(xs, ys):
    """Least-squares slope of ys against xs (both same length)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def _is_spike(values):
    """True when any day jumps more than SPIKE_JUMP over the previous day."""
    for prev, cur in zip(values, values[1:]):
        if prev > 0 and cur > SPIKE_JUMP * prev:
            return True
    return False


def _project(game):
    """Projected total visits 30 days after the snapshot, or None for spikes."""
    daily = game.get("daily_visits") or []
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    if not nonzero:
        return 0.0
    amounts = [v for _, v in nonzero]
    if _is_spike(amounts):
        return None

    visits = game.get("visits") or 0
    fav_share = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    session = game.get("avg_session_min") or 0.0
    last_level = float(amounts[-1])

    if len(nonzero) <= LAUNCH_MAX_DAYS:
        quality = 1.0
        if fav_share < LAUNCH_FAV_FLOOR or session < LAUNCH_SESSION_FLOOR:
            quality = LAUNCH_WEAK_FACTOR
        future = HORIZON * last_level * math.exp(LAUNCH_GROWTH * MID_HORIZON) * quality
        return visits + future

    days = [i for i, _ in nonzero]
    logs = [math.log(v) for v in amounts]
    growth = _slope(days, logs)
    recent = nonzero[-5:]
    recent_growth = _slope([i for i, _ in recent], [math.log(v) for _, v in recent])
    growth = SLOPE_SHRINK * growth
    growth = max(SLOPE_MIN, min(SLOPE_MAX, growth))

    quality = 1.0 + FAV_WEIGHT * (fav_share - FAV_REF)
    quality += SESSION_WEIGHT * (session - SESSION_REF) / 20.0
    quality = max(QUALITY_MIN, min(QUALITY_MAX, quality))
    quality *= math.exp(-DECEL_WEIGHT * (recent_growth - growth))
    quality = max(DECEL_MIN, min(DECEL_MAX, quality))

    future = HORIZON * last_level * math.exp(growth * MID_HORIZON) * quality
    return visits + future


def _drift(games, big_only, window):
    """Total daily visits in the last `window` days over the first `window`."""
    first_total = 0
    last_total = 0
    for game in games:
        if big_only and (game.get("visits") or 0) < ELIGIBLE_BELOW:
            continue
        series = game.get("daily_visits") or []
        first_total += sum(series[:window])
        last_total += sum(series[len(series) - window:])
    if first_total <= 0:
        return 1.0
    return last_total / first_total


def main():
    # The sandbox hands the case in through mounts: on the container
    # drivers they are /input and /output; every driver also names them in
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, which is what the process
    # driver uses. Prefer the variables, fall back to the literal paths.
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = sorted(f for f in os.listdir(input_dir) if f.endswith(".in"))
    if not in_files:
        return
    in_name = in_files[0]
    with open(os.path.join(input_dir, in_name), encoding="utf-8") as fh:
        snapshot = json.load(fh)
    games = snapshot.get("games") or []
    if not games:
        ranked = []
    else:
        n_days = len(games[0].get("daily_visits") or [])
        window = min(7, n_days // 2) if n_days >= 2 else 1
        drift_all = _drift(games, False, window)
        drift_big = _drift(games, True, window)

        projected = []
        for game in games:
            if (game.get("visits") or 0) >= ELIGIBLE_BELOW:
                continue
            total = _project(game)
            if total is None:
                continue
            projected.append((total, game["id"]))
        projected.sort(key=lambda item: (-item[0], item[1]))

        if drift_big >= VIRAL_DRIFT_BIG:
            week = "viral"
        elif drift_big < DEAD_DRIFT_BIG and drift_all < DEAD_DRIFT_ALL:
            week = "dead"
        else:
            week = "normal"

        if week == "dead":
            ranked = [gid for total, gid in projected if total >= DEAD_EXTREME][:10]
        else:
            low, high = (5, 10) if week == "viral" else (3, 7)
            strong = [item for item in projected if item[0] >= TARGET_VISITS]
            count = len(strong)
            count = max(low, min(high, count))
            ranked = [gid for _, gid in strong[:count]]

    os.makedirs(output_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out"
    with open(os.path.join(output_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
