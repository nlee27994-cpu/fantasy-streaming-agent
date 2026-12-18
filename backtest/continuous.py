"""Does learning during the season help? Walk-forward with in-season
retraining, the way the live agent works:

  static      train once on earlier seasons only (what the agent did so far)
  in-season   retrain every 14 days on earlier seasons + this season's games
              so far, with this season's games weighted x1 or x3

Scores minutes and points-per-minute separately, then points, then the two
decisions from backtest/scenarios.py.

    python -m backtest.continuous
"""

from pathlib import Path

import numpy as np
import pandas as pd

from backtest import models, scenarios

DATA = Path("data")
TESTS = [2024, 2025, 2026]
EVERY = pd.Timedelta(days=14)


def walk(df, season, make, cur_weight=None):
    """Predictions for every row of `season`; cur_weight None = static."""
    prior = df[df.season < season]
    test = df[df.season == season].reset_index(drop=True)
    if cur_weight is None:
        m = make().fit(prior)
        return m, {"all": m.parts(test) if hasattr(m, "parts") else (None, None),
                   "pts": m.predict(test)}
    mins = np.full(len(test), np.nan)
    rate = np.full(len(test), np.nan)
    pts = np.full(len(test), np.nan)
    start, last = test.game_date.min(), test.game_date.max()
    cut = start
    while cut <= last:
        block = ((test.game_date >= cut) & (test.game_date < cut + EVERY)).to_numpy()
        seen = df[(df.season == season) & (df.game_date < cut)]
        train = pd.concat([prior, seen])
        w = np.r_[np.ones(len(prior)), np.full(len(seen), cur_weight)]
        m = make().fit(train, weight=w)
        if block.any():
            sub = test[block]
            mm, rr = m.parts(sub)
            mins[block], rate[block], pts[block] = mm, rr, mm * rr
        cut += EVERY
    return None, {"all": (mins, rate), "pts": pts}


def main():
    df = pd.read_parquet(DATA / "features.parquet")
    df = df.dropna(subset=["fpts_l3", "fpts_l7", "fpts_szn", "min_l3", "min_szn", "week_fpts"])
    acc_rows, s1, s2 = [], {}, {}
    for season in TESTS:
        test = df[df.season == season].reset_index(drop=True)
        print(f"Season {season}", flush=True)
        variants = {}
        variants["Live ensemble (static)"] = {"pts": models.Stack().fit(df[df.season < season])
                                              .predict(test), "all": (None, None)}
        _, variants["Minutes x rate (static)"] = walk(df, season, models.MinutesRate)
        _, variants["Minutes x rate, in-season x1"] = walk(df, season, models.MinutesRate, 1.0)
        _, variants["Minutes x rate, in-season x3"] = walk(df, season, models.MinutesRate, 3.0)
        variants["Last-7 average"] = {"pts": test.fpts_l7.to_numpy(),
                                      "all": (test.min_l7.to_numpy(), test.fpm_l15.to_numpy())}
        played = (test.minutes >= 6).to_numpy()
        actual_fpm = (test.fpts / test.minutes.clip(lower=1)).to_numpy()
        for name, v in variants.items():
            m, r = v["all"]
            acc_rows.append({
                "season": season, "model": name,
                "minutes MAE": np.nan if m is None else np.mean(np.abs(m - test.minutes)),
                "pts/min MAE": np.nan if r is None else
                    np.average(np.abs(r - actual_fpm)[played], weights=test.minutes[played]),
                "points MAE": np.mean(np.abs(v["pts"] - test.fpts)),
            })
        preds = {k: v["pts"] for k, v in variants.items()}
        for store, groups in ((s1, scenarios.streamer_days(test)),
                              (s2, scenarios.injury_events(test))):
            for name, r in scenarios.evaluate(groups, test, preds).items():
                for k, val in r.items():
                    store.setdefault(name, {}).setdefault(k, []).append(val)
        print(pd.DataFrame(acc_rows[-len(variants):]).round(3).to_string(index=False), flush=True)

    pd.set_option("display.width", 200)
    acc = pd.DataFrame(acc_rows).groupby("model", sort=False).mean(numeric_only=True)
    print("\n=== Accuracy per player-game, 2023-24 .. 2025-26 ===")
    print(acc.drop(columns="season").round(3).to_string())
    cat = lambda s: {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in s.items()}
    for title, store in (("S1 daily streamer pick", s1), ("S2 injury fill-in pick", s2)):
        print(f"\n=== {title}, vs live ensemble ===")
        print(scenarios.summarize(cat(store), baseline="Live ensemble (static)")
              .to_string(index=False))


if __name__ == "__main__":
    main()
