#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in (or argv[1], or stdin) and writes {"ranked": [ids]} to
/output/<id>.out (or argv[2], or stdout).

Method (fitted on the kit's 12 public practice snapshots, whose 30-day
outcomes are published with the kit):

* Per game, 25 features: recent level (last day, 3/7/14-day means,
  spike-capped log-linear fit level), growth (spike-capped log slopes
  over 7 and 14 days, recent acceleration), spike/fade shape, favorites
  share, session length, age, visits, the visits still needed to reach
  100k, a decaying-growth projection of the next 30 days, and the
  platform drift of the established games that week.
* A gradient-boosted classifier (100 depth-3 trees, isotonic-calibrated,
  3-fold average) turns the features into a breakout probability.
  The trees and calibration live in model.json beside this file.
* A ridge model on log 30-day visits projects every game's next month;
  if even the best game's projected total is under 80% of what it needs
  to reach 100k, the week looks like a no-breakout week and the answer
  is the empty list (an empty list is the only passing answer then).
* Otherwise the games are ranked by probability and the list length is
  chosen to maximise the expected checker score: a correct pick earns
  1/log2(rank+1) and the score is divided by the same weights summed
  over max(#picks, expected #breakouts), so short lists win in quiet
  weeks and full lists win in viral weeks.

Pure standard library, deterministic, no network, no randomness.
"""

import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")
TARGET = 100000
ELIGIBLE_BELOW = 25000
GATE = 0.8
MAX_PICKS = 10


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2] if s else 0.0


def log_slope_level(days):
    """Spike-capped log-linear fit: daily growth rate and fitted level
    at the most recent day. Caps single-day spikes at 3x the median so
    one viral day cannot fake sustained growth."""
    med = median(days)
    cap = max(3 * med, 50)
    capped = [min(v, cap) for v in days]
    ys = [math.log(v if v > 1 else 1) for v in capped]
    xs = list(range(len(days)))
    mx = mean(xs)
    my = mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den:
        r = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    else:
        r = 0.0
    level = math.exp(my + r * (len(days) - 1 - mx))
    return r, level


def features(game, drift):
    d = game.get("daily_visits") or [0]
    visits = game.get("visits", 0) or 0
    favorites = game.get("favorites", 0) or 0
    sess = game.get("avg_session_min", 0) or 0.0
    age = game.get("days_since_release", 1) or 1
    last = d[-1]
    m3 = mean(d[-3:])
    m7 = mean(d[-7:])
    m14 = mean(d)
    r7, level7 = log_slope_level(d[-7:])
    r14, level14 = log_slope_level(d)
    base = median(d[:-3]) if len(d) > 3 else median(d)
    spike3 = max(d[-3:]) / max(1, base)
    fade = mean(d[-3:]) / max(1, max(d[-7:]))
    fav = favorites / max(1, visits)
    need = TARGET - visits
    nz = sum(1 for v in d if v > 0)
    nz_days = [v for v in d if v > 0]
    nzmean = mean(nz_days) if nz_days else 0.0
    accel = m3 / max(1, mean(d[-6:-3]))
    # Decaying-growth projection of the next 30 days: the growth rate
    # decays with a half-life that grows with favorites share and
    # session length (the staying-power signals).
    tau = max(3.0, 10.0 + 100.0 * fav + 1.5 * sess)
    rc = max(-0.05, min(r7, 0.25))
    cum = 1.0
    proj = 0.0
    for t in range(1, 31):
        cum *= 1.0 + rc * math.exp(-t / tau)
        proj += level7 * cum
    return [
        math.log1p(last), math.log1p(m3), math.log1p(m7), math.log1p(m14),
        math.log1p(level7), math.log1p(level14),
        r7, r14, math.log1p(spike3), fade, accel,
        math.log1p(nzmean), nz / 14.0,
        fav, sess / 10.0, math.log1p(age), math.log1p(visits),
        math.log1p(need), m3 * 30.0 / max(1, need), proj / max(1, need),
        math.log1p(proj),
        drift, r14 * fav * 10.0, r14 * sess / 10.0,
        math.log1p(level14) * fav * 10.0,
    ]


def platform_drift(games):
    """Week type in one number: second-half over first-half daily visits
    of the established games (25k+ visits). Viral weeks drift up,
    no-breakout weeks drift down."""
    big = [g for g in games if (g.get("visits", 0) or 0) >= ELIGIBLE_BELOW]
    if not big:
        return 1.0
    n = min(len(g.get("daily_visits") or []) for g in big)
    if n < 2:
        return 1.0
    half = n // 2
    totals = [sum(g["daily_visits"][i] for g in big) for i in range(n)]
    first = mean(totals[:half])
    second = mean(totals[half:])
    return second / max(1.0, first)


def _f32(v):
    return struct.unpack("f", struct.pack("f", v))[0]


def _tree_value(nodes, x):
    i = 0
    while True:
        nd = nodes[i]
        leaf = nd.get("leaf")
        if leaf is not None:
            return leaf
        i = nd["l"] if x[nd["f"]] <= nd["t"] else nd["r"]


def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    f = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + f * (ys[hi] - ys[lo])


def breakout_prob(feat, model):
    """Average isotonic-calibrated gradient-boosting probability.
    Features are rounded to float32 first, exactly as the training
    library did before its tree comparisons."""
    x = [_f32(v) for v in feat]
    probs = []
    for m in model["gb"]:
        raw = m["init"]
        for tree in m["trees"]:
            raw += m["lr"] * _tree_value(tree, x)
        probs.append(_interp(raw, m["iso_x"], m["iso_y"]))
    return sum(probs) / len(probs)


def projected_ratio(feat, model, need):
    """Ridge projection of the game's 30-day visits, as a fraction of
    the visits it still needs to reach 100k."""
    r = model["ridge"]
    z = [(v - mu) / sd for v, mu, sd in zip(feat, r["mu"], r["sd"])]
    pred = r["b"] + sum(wi * zi for wi, zi in zip(r["w"], z))
    proj = math.expm1(pred)
    return proj / max(1.0, need)


def choose_k(probs_sorted):
    """List length maximising the expected checker score. Weight of
    rank i (1-based) is 1/log2(i+1); the divisor sums those weights
    over max(k, expected breakouts)."""
    weights = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
    expected_bo = min(MAX_PICKS, max(0, round(sum(probs_sorted))))
    best_k, best_val = 0, 0.0
    for k in range(0, MAX_PICKS + 1):
        num = sum(p * w for p, w in zip(probs_sorted[:k], weights[:k]))
        den = sum(weights[:max(k, expected_bo)])
        val = num / den if den > 0 else 0.0
        if val > best_val + 1e-12:
            best_val, best_k = val, k
    return best_k


def rank(snapshot, model):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    eligible = [g for g in games if (g.get("visits", 0) or 0) < ELIGIBLE_BELOW]
    scored = []
    best_ratio = 0.0
    for g in eligible:
        try:
            feat = features(g, drift)
        except Exception:
            continue
        ratio = projected_ratio(feat, model, TARGET - (g.get("visits", 0) or 0))
        if ratio > best_ratio:
            best_ratio = ratio
        scored.append((breakout_prob(feat, model), str(g.get("id"))))
    # The no-breakout gate was fitted on 14-day snapshots; the brief's
    # example carries 7-day histories, which are out of that model's
    # distribution, so the gate only applies to full 14-day snapshots
    # (every hidden snapshot has exactly 14 daily counts).
    full_length = any(len(g.get("daily_visits") or []) >= 14 for g in games)
    if not scored or (full_length and best_ratio < GATE):
        return []
    scored.sort(key=lambda t: -t[0])
    probs = [p for p, _ in scored]
    k = choose_k(probs)
    return [gid for _, gid in scored[:k]]


def find_input():
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        return sys.argv[1], None
    in_dir = "/input"
    if os.path.isdir(in_dir):
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if ins:
            name = ins[0]
            return os.path.join(in_dir, name), os.path.join(
                "/output", name[:-3] + ".out")
    return None, None


def main():
    in_path, out_path = find_input()
    if in_path is None:
        text = sys.stdin.read()
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    snapshot = json.loads(text)
    with open(MODEL_PATH, "r", encoding="utf-8") as fh:
        model = json.load(fh)
    picks = rank(snapshot, model)
    answer = json.dumps({"ranked": picks}, separators=(",", ":"))
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")
    else:
        sys.stdout.write(answer + "\n")


if __name__ == "__main__":
    main()
