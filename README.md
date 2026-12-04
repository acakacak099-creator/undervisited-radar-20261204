[![competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/acakacak099-creator/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/acakacak099-creator/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
[u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 total, 15 places paid).

`main.py` (Python 3.13, standard library only) reads one JSON snapshot from
`/input/<id>.in` and writes a ranked list of at most 10 eligible game ids to
`/output/<id>.out`: the games under 25,000 total visits it expects to pass
100,000 visits within the 30 days after the snapshot, likeliest first.

## How it ranks

For every eligible game it scores the chance of breaking out from the game's
own 14-day history, fitted on the kit's 12 public practice snapshots (whose
30-day outcomes the kit ships):

- **Level**: recent daily visits (`last3`) against the daily rate the game
  still needs to reach 100,000.
- **Growth**: the log-linear growth rate of daily visits over the game's
  active days (new launches, whose history starts with zeros, are measured
  only over the days since their first nonzero day), plus the recent
  7-day trend.
- **Staying power**: share of visits that became favorites, and average
  session length.
- **Shape penalties**: one-day spikes that fade (high max/mean, falling
  recent days) are down-weighted; older games slightly so.

The features feed a small logistic model (fitted weights embedded in
`main.py`); games are ranked by predicted breakout probability. The number
of picks is chosen greedily: picks are added in probability order while the
expected score (correct picks earn `1/log2(rank+1)`, wrong picks dilute the
denominator) keeps rising, up to 10. When no game looks likely enough, the
program writes an empty list — the only answer that scores on a week where
nothing breaks out.

Deterministic: no randomness, no clock, no network. Two runs on the same
input write byte-identical output.
