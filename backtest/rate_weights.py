"""How should fantasy points per minute weight recent games?

For every game a player plays (6+ minutes), estimate his FP/min from his
EARLIER games only, many ways, and score against what he did:

  rate = (decayed points + K x prior) / (decayed minutes + K)

  decay  half-life of h games (each game's points AND minutes are weighted,
         so a 4-minute cameo counts little), or no decay (season to date)
  K      phantom minutes at the prior rate (shrinks small samples)
  prior  his position's average, or his own previous-season rate

Error = |estimate - actual FP/min|, weighted by the game's minutes. The
choice is made on 2021-22 .. 2024-25 and then checked on 2025-26.

    python -m backtest.rate_weights
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from backtest import features

DATA = Path("data")
HALF_LIVES = [2, 3, 5, 8, 12, 20, 35, None]   # None = no decay
KS = [0, 25, 50, 100, 200, 400]
PRIORS = ["position", "last season"]
SELECT, HOLDOUT = [2022, 2023, 2024, 2025], 2026


def decayed_sums(x: np.ndarray, groups: np.ndarray, h) -> np.ndarray:
    """Sum of earlier values with weight 0.5**(games ago / h), per group."""
    lam = 1.0 if h is None else 0.5 ** (1.0 / h)
    out = np.empty_like(x, dtype=float)
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(x)]
    for a, b in zip(starts[:-1], starts[1:]):
        incl = lfilter([1.0], [1.0, -lam], x[a:b])  # S_t = lam*S_{t-1} + x_t
        out[a:b] = np.r_[0.0, incl[:-1]]               # only games BEFORE t
    return out


def main():
    df = features.load(DATA)
    df = df[df.available & ~df.dnp & (df.minutes > 0)].sort_values(["season", "athlete_id", "game_date"])
    df = df.reset_index(drop=True)
    key = (df.season.astype(np.int64) * 10_000_000 + df.athlete_id.astype(np.int64)).to_numpy()
    df["n_before"] = df.groupby(["season", "athlete_id"]).cumcount()

    # priors, from information available before the game
    seas = df.groupby(["season", "athlete_id"]).agg(f=("fpts", "sum"), m=("minutes", "sum"))
    last = (seas.f / seas.m.clip(lower=1)).where(seas.m >= 300).rename("last_rate").reset_index()
    last["season"] += 1
    df = df.merge(last, on=["season", "athlete_id"], how="left")
    pos_prev = (df.groupby(["season", "pos"]).fpts.sum() / df.groupby(["season", "pos"]).minutes.sum())
    pos_prev = pos_prev.rename("pos_rate").reset_index().assign(season=lambda d: d.season + 1)
    df = df.merge(pos_prev, on=["season", "pos"], how="left")
    df["pos_rate"] = df.pos_rate.fillna(df.fpts.sum() / df.minutes.sum())
    df = df.sort_values(["season", "athlete_id", "game_date"]).reset_index(drop=True)

    test = (df.minutes >= 6) & (df.n_before >= 3)
    actual = (df.fpts / df.minutes).to_numpy()
    w = df.minutes.to_numpy()
    f, m = df.fpts.to_numpy(float), df.minutes.to_numpy(float)
    rows = []
    for h in HALF_LIVES:
        sf, sm = decayed_sums(f, key, h), decayed_sums(m, key, h)
        for k, prior in product(KS, PRIORS):
            if k == 0 and prior != PRIORS[0]:
                continue  # prior irrelevant without shrinkage
            p = df.pos_rate.to_numpy() if prior == "position" else \
                df.last_rate.fillna(df.pos_rate).to_numpy()
            est = (sf + k * p) / np.maximum(sm + k, 1e-9)
            err = np.abs(est - actual)
            for season in sorted(df.season.unique()):
                sel = (test & (df.season == season)).to_numpy()
                rows.append({"half-life (games)": h or "none (season)", "K": k, "prior": prior,
                             "season": season, "err": np.average(err[sel], weights=w[sel]),
                             "n": sel.sum()})
    r = pd.DataFrame(rows)
    sel = r[r.season.isin(SELECT)].groupby(["half-life (games)", "K", "prior"], sort=False).err.mean()
    hold = r[r.season == HOLDOUT].set_index(["half-life (games)", "K", "prior"]).err
    table = pd.DataFrame({"2022-25 error": sel, "2025-26 error": hold}).sort_values("2022-25 error")
    pd.set_option("display.width", 160)
    print(f"{int(r[r.season == HOLDOUT].n.iloc[0]):,} test games in 2025-26\n")
    print("Best 12 (chosen on 2021-22 .. 2024-25):")
    print(table.head(12).round(4).to_string())
    print("\nReference points:")
    for idx in [("none (season)", 0, "position"), (5, 0, "position"), (12, 0, "position")]:
        print(f"  {idx}: {table.loc[idx].round(4).to_dict()}")
    print("\nBest per half-life:")
    best = table.reset_index().groupby("half-life (games)", sort=False).first()
    print(best.round(4).to_string())
    table.to_csv(DATA / "rate_weights.csv")


if __name__ == "__main__":
    main()
