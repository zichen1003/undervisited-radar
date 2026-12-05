# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster that ranks Roblox games under 25,000 visits by their chance
of passing 100,000 visits within the next 30 days, likeliest first.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty, $500 in USDC.

Referral code: `vf6yenpr` — https://make.fun

## How it works

`main.py` reads one snapshot (`{"snapshot_date": ..., "games": [...]}`)
from `/input/<id>.in` and writes `{"ranked": [...]}` (at most 10 game
ids) to `/output/<id>.out`. Pure Python standard library, deterministic,
no network.

The model was fitted on the kit's 12 public practice snapshots, whose
30-day outcomes ship with the kit:

* **Features (25 per game):** recent level (last day, 3/7/14-day means,
  spike-capped log-linear fit level), growth (spike-capped log slopes
  over 7 and 14 days, recent acceleration), spike/fade shape, favorites
  share, session length, age, visits, visits still needed to reach
  100k, a decaying-growth projection of the next 30 days, and the
  platform drift of the established games that week.
* **Ranker:** a gradient-boosting classifier (100 depth-3 trees,
  isotonic-calibrated, 3-fold average) that turns the features into a
  breakout probability. Trees and calibration live in `model.json`.
* **No-breakout gate:** a ridge model on log 30-day visits projects
  every game's next month. If even the best game is projected under
  80% of what it needs to reach 100k, the week looks like a
  no-breakout week and the answer is the empty list — the only passing
  answer in such a week.
* **List length:** chosen to maximise the expected checker score. A
  correct pick at rank *i* earns 1/log2(*i*+1) and the score is divided
  by the same weights summed over max(#picks, expected #breakouts), so
  short lists win in quiet weeks and full lists win in viral weeks.

What the data says: steady growers with high favorites share and long
sessions break out; one-day spikes fade within days and are the main
trap. A few games are flat at the snapshot and only start rising
later — nothing in the snapshot shows that, so they are missed.

## Local results (kit checker, bar 0.4)

| case | score | | case | score |
|------|-------|-|------|-------|
| ex1  | 1.000 | | p07  | 1.000 |
| p01  | 0.704 | | p08  | 1.000 |
| p02  | 0.637 | | p09  | 1.000 |
| p03  | 0.805 | | p10  | 1.000 |
| p04  | 0.723 | | p11  | 1.000 |
| p05  | 0.586 | | p12  | 1.000 |
| p06  | 0.692 | | | |

13/13 public examples pass. Leave-one-case-out (honest estimate, model
retrained without each case): 10/12 pass at bar 0.4.

## Run it

```sh
python3 main.py <snapshot.in> <answer.out>
```

With no arguments it reads the single `.in` file under `/input` and
writes the matching `.out` under `/output`, as the grader runs it.
Each case runs in well under a second.

## Files

* `main.py` — the entrypoint: feature extraction, model inference,
  ranking.
* `model.json` — fitted weights: gradient-boosting trees, isotonic
  calibration, and ridge weights (a text data file the program reads).
* `LICENSE` — MIT.
