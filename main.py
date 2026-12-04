"""Undervisited Radar: rank the Roblox games under 25,000 visits most likely
to pass 100,000 visits within the 30 days after the snapshot.

Reads one JSON snapshot from /input/<id>.in (or from argv / stdin as a
fallback) and writes {"ranked": [...]} to /output/<id>.out.

Model: a logistic regression over each eligible game's own 14-day history,
fitted on the kit's 12 public practice snapshots (whose 30-day outcomes the
kit ships). Features: recent daily visits against the daily rate still
needed to reach 100,000; the log-linear growth rate of daily visits over the
game's active days (days since its first nonzero day) and over the last
7 active days; the recent-to-early level ratio; favorites share; session
length; one-day spike and variance penalties; days since release. The week
is first classified from platform-wide drift: when the whole platform drifts
down AND fewer than 36% of eligible games are growing AND the median eligible
growth rate is negative, the week looks like one where nothing breaks out
and the program answers an empty list -- the only answer that scores there.
Otherwise games are ranked by predicted breakout probability and picks are
added greedily while the expected score keeps rising (a correct pick at rank
i earns 1/log2(i+1); a wrong pick dilutes the denominator), up to 10. The
expected breakout count feeding that rule is shrunk by 0.8, because the raw
probabilities run generous in the tail and the unshrunk rule over-picks.

Deterministic: no randomness, no clock, no network. Standard library only.
"""

import json
import math
import os
import sys

# Logistic model fitted on the kit's 12 practice snapshots (2,325 eligible
# games; leave-one-snapshot-out: 10/12 practice weeks pass at the 0.4 bar,
# including all three no-breakout weeks via the week gate below).
INTERCEPT = -5.5978
# feature order: log(last3), g_rate, g_recent, fav_share, sess/20,
# log(days+1), accel, spike, lastday, active_days, flat, log(need),
# log(last7/first7), cv, g_rate*log(last3)
WEIGHTS = [1.5744, -0.1557, 0.0149, 0.3817, 0.3171, -0.3662, -0.4176,
           -1.1554, 0.6071, 0.2566, -0.0037, 0.1242, 1.2167, -0.6624,
           0.8828]
MEAN = [4.7201, 0.0149, 0.0143, 0.0525, 0.6949, 3.6517, 1.4453, 1.9647,
        1.0093, 11.9316, 0.1040, 11.4470, 0.1822, 0.3891, 0.0974]
SCALE = [1.6033, 0.0860, 0.1420, 0.0298, 0.3874, 1.4809, 2.4514, 1.4993,
         0.2913, 4.0278, 0.1703, 0.0715, 0.6397, 0.4415, 0.5035]

MAX_PICKS = 10
BREAKOUT_AT = 100000
ELIGIBLE_UNDER = 25000


def log_slope(days):
    """Slope of log(daily+1) against day index; 0 for too-short series."""
    n = len(days)
    if n < 3:
        return 0.0
    xs = list(range(n))
    mx = (n - 1) / 2.0
    logs = [math.log(v + 1) for v in days]
    ml = sum(logs) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0
    return sum((x - mx) * (l - ml) for x, l in zip(xs, logs)) / var


def game_features(g):
    dv = g["daily_visits"]
    first = 0
    while first < len(dv) and dv[first] == 0:
        first += 1
    act = dv[first:]
    n = len(act)
    if n == 0:
        return [0.0] * len(WEIGHTS)
    last3 = sum(act[-3:]) / min(3, n)
    last7 = sum(act[-7:]) / min(7, n)
    first7 = sum(act[:7]) / min(7, n)
    mean = sum(act) / n
    g_rate = log_slope(act)
    g_recent = log_slope(act[-7:])
    prev3 = sum(act[-6:-3]) / 3.0 if n >= 6 else last3
    accel = last3 / max(prev3, 1.0)
    need = BREAKOUT_AT - g["visits"]
    flat = last3 / (need / 30.0) if need > 0 else 0.0
    spike = max(act) / max(mean, 1.0)
    lastday = act[-1] / max(last3, 1.0)
    var = sum((v - mean) ** 2 for v in act) / n
    cv = math.sqrt(var) / max(mean, 1.0)
    log_last3 = math.log(max(last3, 1.0))
    fav = g["favorites"] / g["visits"] if g["visits"] else 0.0
    return [log_last3, g_rate, g_recent, fav,
            g["avg_session_min"] / 20.0, math.log(g["days_since_release"] + 1),
            accel, spike, lastday, float(n), flat, math.log(max(need, 1)),
            math.log(max(last7, 1.0)) - math.log(max(first7, 1.0)),
            cv, g_rate * log_last3]


def breakout_probability(g):
    feats = game_features(g)
    z = INTERCEPT
    for w, x, mu, sd in zip(WEIGHTS, feats, MEAN, SCALE):
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def week_looks_dead(games, eligible):
    """True when the week looks like one where nothing breaks out: the
    whole platform's daily visits drift down, fewer than 36% of eligible
    games are growing at all, and the median eligible growth rate is
    negative. On the 12 practice snapshots this fires exactly on the three
    no-breakout weeks and on none of the nine breakout weeks."""
    first7 = sum(sum(g["daily_visits"][:7]) for g in games)
    last7 = sum(sum(g["daily_visits"][-7:]) for g in games)
    drift = (last7 - first7) / max(first7, 1)
    if drift >= 0.07:
        return False
    rates = sorted(log_slope(g["daily_visits"][next(
        (i for i, v in enumerate(g["daily_visits"]) if v), len(g["daily_visits"])) :])
        for g in eligible)
    if not rates:
        return True
    frac_growing = sum(1 for r in rates if r > 0) / len(rates)
    median_rate = rates[len(rates) // 2]
    return frac_growing < 0.36 and median_rate < -0.005


def rank_games(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_UNDER]
    if not eligible:
        return []
    if week_looks_dead(games, eligible):
        return []
    scored = sorted(((breakout_probability(g), g["id"]) for g in eligible),
                    key=lambda t: (-t[0], t[1]))
    # The probabilities run generous in the tail, so shrink the expected
    # breakout count by 0.8 before the greedy pick-count rule uses it;
    # without the shrink the rule over-picks and the extra wrong picks
    # dilute the score.
    expected = 0.8 * sum(p for p, _ in scored[:40])
    rank_weights = [1.0 / math.log2(i + 1) for i in range(1, 21)]
    best_k, best_val, cum = 0, 0.0, 0.0
    expected_count = round(expected)
    for k in range(1, min(MAX_PICKS, len(scored)) + 1):
        cum += scored[k - 1][0] * rank_weights[k - 1]
        if expected_count > 0:
            denom_n = max(k, min(expected_count, MAX_PICKS))
        else:
            denom_n = k
        denom = sum(rank_weights[:denom_n])
        val = cum / denom if denom else 0.0
        if val > best_val:
            best_val, best_k = val, k
    return [gid for _, gid in scored[:best_k]]


def resolve_paths(argv):
    """Input/output paths: argv first, then the /input single-file
    convention the grader uses, then env vars, then stdin/stdout."""
    if len(argv) >= 3:
        return argv[1], argv[2]
    for var_in, var_out in (("MAKEFUN_INPUT_PATH", "MAKEFUN_OUTPUT_PATH"),
                            ("INPUT_PATH", "OUTPUT_PATH")):
        if os.environ.get(var_in):
            return os.environ[var_in], os.environ.get(var_out, "-")
    try:
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
    except OSError:
        ins = []
    if len(ins) == 1:
        stem = ins[0][:-3]
        return os.path.join("/input", ins[0]), os.path.join("/output", stem + ".out")
    if len(ins) > 1:
        stem = ins[0][:-3]
        return os.path.join("/input", ins[0]), os.path.join("/output", stem + ".out")
    return "-", "-"


def main(argv):
    in_path, out_path = resolve_paths(argv)
    if in_path == "-":
        text = sys.stdin.read()
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    snapshot = json.loads(text)
    ranked = rank_games(snapshot)
    answer = json.dumps({"ranked": ranked})
    if out_path == "-":
        sys.stdout.write(answer + "\n")
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(answer + "\n")


if __name__ == "__main__":
    main(sys.argv)
