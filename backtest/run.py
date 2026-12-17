"""Backtest: which model best predicts a player's fantasy points when
teammates are out?

    python -m backtest.run            # downloads ~3.5 MB once, then runs

Train on 2021-22 .. 2024-25, test once on 2025-26. Claude is deliberately not
one of the models: it has read about these seasons, so it can't be tested on
them fairly.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from backtest import features, models

DATA = Path("data")
TRAIN = [2022, 2023, 2024, 2025]
TEST = 2026


def score(name, pred, df):
    err = pred - df.fpts.to_numpy()
    ok = ~np.isnan(pred)
    corr = np.corrcoef(pred[ok], df.fpts.to_numpy()[ok])[0, 1]
    return {"model": name, "rows": int(ok.sum()), "MAE": round(np.nanmean(np.abs(err)), 2),
            "bias": round(np.nanmean(err), 2), "corr": round(corr, 3)}


def main():
    cache = DATA / "features.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        features.download(DATA)
        df = features.build(features.load(DATA))
        df.to_parquet(cache)
    df = df.dropna(subset=["fpts_l3", "fpts_l7", "fpts_szn", "min_l3", "min_szn"])

    train, test = df[df.season.isin(TRAIN)], df[df.season == TEST]
    fitted = {
        "C fitted share": models.FittedShare().fit(train),
        "D linear (all features)": models.LinearModel().fit(train),
        "E boosted trees": models.BoostedTrees().fit(train),
        "F trees + game context": models.BoostedTreesContext().fit(train),
        "G two-stage (minutes x rate)": models.TwoStage().fit(train),
        "H ensemble (D + F)": models.Ensemble().fit(train),
    }
    preds = {
        "A recent average (ignores absences)": models.model_a_recent_average(test),
        "B agent rule today": models.model_b_agent_rule(test),
        **{k: m.predict(test) for k, m in fitted.items()},
    }

    slices = {
        "All player-games": np.ones(len(test), bool),
        "Teammate newly out, player under 28 MPG": ((test.vac_fresh > 0) & (test.min_l7 < 28)).to_numpy(),
        "Same-position teammate newly out, under 24 MPG":
            ((test.vac_fresh_pos >= 15) & (test.min_l7 < 24)).to_numpy(),
        "Teammate just returned, player under 28 MPG": ((test.ret_min > 0) & (test.min_l7 < 28)).to_numpy(),
    }
    print(f"Train: {len(train):,} player-games (2021-22 to 2024-25). Test: {len(test):,} (2025-26)\n")
    for label, mask in slices.items():
        sub = test[mask]
        table = pd.DataFrame([score(n, p[mask], sub) for n, p in preds.items()])
        print(f"## {label} ({mask.sum():,} player-games, actual avg {sub.fpts.mean():.1f} fpts)")
        print(table.sort_values("MAE").to_string(index=False), "\n")

    c = fitted["C fitted share"].share
    print("Learned from training seasons, extra minutes per game for a player:")
    for name, coef in zip(["per vacated same-position minute (new absence)",
                           "per vacated minute (absence over a week old)",
                           "per minute of a same-position teammate returning"], c.coef_):
        print(f"  {name}: {coef:+.3f}")


if __name__ == "__main__":
    main()
