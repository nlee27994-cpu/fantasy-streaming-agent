"""Declining-player tracker backtest: who is about to lose fantasy value?

Same checkpoints as backtest/breakouts.py (every 14 days, every player with
8+ games, 2022-23 .. 2025-26; only games before the checkpoint are used),
turned around: which signals say a player's next 60 days will be WORSE?

Two questions, scored separately:
  decline  next 60 days vs last season (FP/G), among players who scored
           20+ FP/G last season: a "real decline" is 6+ FP/G lower.
  falling  next 60 days vs his season average so far, among players at
           20+ FP/G this season: a "real fall" is 5+ FP/G lower.

Each variant ranks the pool by predicted change (most negative first); we
score its 15 lowest at every checkpoint, walk-forward (fit on earlier
seasons, test on 2023-24 .. 2025-26).

    python -m backtest.breakouts   # builds data/breakout_snapshots.parquet
    python -m backtest.declines
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from backtest.breakouts import (INJURY, SIGNALS, Learned, Retention, boot_diff, v_hot,
                                v_injury_aware, v_min_rate, v_season)

DATA = Path("data")
TOP = 15
POOL_MIN = 20          # only players who matter: 20+ FP/G on the task's baseline
TASKS = {"decline": ("baseline", 6), "falling": ("s_fpg", 5)}


def v_return_aware(r):
    """Assume teammates who are out come back: minutes = what he plays with
    the team whole (injury-aware with none of the fill-in minutes kept)."""
    return v_injury_aware(r, keep=0.0)


def v_reversion(r):
    """Shooting luck fades: recent FP/min pulled halfway back to his prior
    on top of the steadying already in fpm_steady, and minutes from
    Retention's view of a loss."""
    prior = r.ls_fpm.fillna(r.e_fpm).fillna(r.s_fpm)
    return r.r_mpg * (0.5 * r.fpm_steady + 0.5 * prior)


class RetentionReverted:
    """Retention-weighted minutes x FP/min pulled back toward his prior by a
    share `w` fit on earlier seasons (players at 20+ FP/G only)."""

    def fit(self, r):
        self.ret = Retention().fit(r)
        pool = r[r.s_fpg >= POOL_MIN]
        mins = self.ret(pool) / pool.fpm_steady
        prior = pool.ls_fpm.fillna(pool.e_fpm).fillna(pool.s_fpm)
        self.w = min(np.linspace(0, 1, 11), key=lambda w: (
            mins * ((1 - w) * pool.fpm_steady + w * prior) - pool.ffpg).abs().mean())
        return self

    def __call__(self, r):
        prior = r.ls_fpm.fillna(r.e_fpm).fillna(r.s_fpm)
        return self.ret(r) / r.fpm_steady * ((1 - self.w) * r.fpm_steady + self.w * prior)


class DropClassifier:
    """Learns P(real drop) straight from the signals; ranks by it. Its FP/G
    estimate (for the error column) is the baseline minus the expected drop."""

    def __init__(self, task, cols):
        self.col, self.need = TASKS[task]
        self.cols = cols

    def fit(self, r):
        r = r[r[self.col] >= POOL_MIN]
        y = (r.ffpg - r[self.col]) <= -self.need
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                min_samples_leaf=40, random_state=0)
        self.m.fit(r[self.cols].astype(float), y)
        drop = (r[self.col] - r.ffpg)[y]
        self.typical = drop.median()
        return self

    def __call__(self, r):
        p = self.m.predict_proba(r[self.cols].astype(float))[:, 1]
        return pd.Series(r[self.col].to_numpy() - p * self.typical, index=r.index)


def score(snap, pred, task):
    col, need = TASKS[task]
    s = snap.assign(pred=pred.to_numpy(), change_pred=pred.to_numpy() - snap[col].to_numpy(),
                    change=snap.ffpg - snap[col])
    s = s[s[col] >= POOL_MIN]
    s["real"] = s.change <= -need
    tops = s.sort_values("change_pred").groupby("cut").head(TOP)
    return ({"pool / checkpoint": s.groupby("cut").size().mean(),
             "bottom-15 actual change": tops.change.mean(),
             "bottom-15 real %": 100 * tops.real.mean(),
             "real ones caught %": 100 * s[s.real].index.isin(tops.index).mean(),
             "MAE, pool": (s.pred - s.ffpg).abs().mean()},
            tops.groupby("cut").change.mean())


def variants(tr, te, keep):
    ret = Retention().fit(tr)(te)
    learn_all = Learned(SIGNALS + INJURY).fit(tr)(te)
    v = {
        "Season average (no change)": v_season(te),
        "Cold hand (last 10 games)": v_hot(te),
        "Recent minutes x steadied FP/min": v_min_rate(te),
        "Injury-aware minutes x FP/min": v_injury_aware(te, keep),
        "Teammates-return minutes x FP/min": v_return_aware(te),
        "Recent minutes x FP/min reverted to prior": v_reversion(te),
        "Retention-weighted minutes x FP/min": ret,
        "Learned, no injury signals": Learned(SIGNALS).fit(tr)(te),
        "Learned, all signals": learn_all,
        "Blend: retention + learned": 0.5 * ret + 0.5 * learn_all,
    }
    rr = RetentionReverted().fit(tr)
    print(f"  {te.season.iloc[0]}: reversion share fit on earlier seasons = {rr.w:.0%}")
    v["Retention minutes x FP/min reverted to prior"] = rr(te)
    for task in TASKS:
        v[f"Drop classifier ({task})"] = DropClassifier(task, SIGNALS + INJURY).fit(tr)(te)
    return v


def main():
    allr = pd.read_parquet(DATA / "breakout_snapshots.parquet")
    fit = allr[allr.season == 2023]
    keep = min(np.linspace(0, 1, 11),
               key=lambda k: (v_injury_aware(fit, k) - fit.ffpg).abs().mean())
    rows, per_cut, preds = [], {}, {}
    for season in [2024, 2025, 2026]:
        tr, te = allr[allr.season < season], allr[allr.season == season]
        for name, p in variants(tr, te, keep).items():
            preds.setdefault(name, []).append(p)
            for task in TASKS:
                if name.startswith("Drop classifier") and task not in name:
                    continue
                m, cuts = score(te, p, task)
                rows.append({"season": season, "task": task, "variant": name, **m})
                per_cut.setdefault((task, name), []).append(cuts)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    for task, title in (("decline", "DECLINE: next 60 days vs last season (20+ FP/G last season)"),
                        ("falling", "FALLING: next 60 days vs season average (20+ FP/G so far)")):
        print(f"\n=== {title}; walk-forward 2023-24 .. 2025-26 ===")
        t = res[res.task == task].groupby("variant", sort=False).mean(numeric_only=True)
        base = pd.concat(per_cut[(task, "Cold hand (last 10 games)")])
        # lower change = better pick, so report (cold hand - variant): > 0 = finds bigger drops
        t["bigger drop vs cold hand [95% CI]"] = [
            boot_diff(base, pd.concat(per_cut[(task, v)])) for v in t.index]
        print(t.drop(columns="season").round(2).sort_values("bottom-15 real %",
                                                            ascending=False).to_string())

    test = allr[allr.season.isin([2024, 2025, 2026])]
    for k in preds:
        test = test.assign(**{k: pd.concat(preds[k]).to_numpy()})
    explain(test)


def explain(test):
    """What do real declines look like? Rates among the 20+ FP/G pool."""
    s = test[test.s_fpg >= POOL_MIN].copy()
    s["fell"] = (s.ffpg - s.s_fpg) <= -5
    print(f"\n=== What preceded a fall (5+ FP/G under season average), {len(s):,} cases, "
          f"base rate {100 * s.fell.mean():.0f}% ===")
    for label, mask in [("recent production fueled by injuries (20+ min out)", s.inj_share >= 20),
                        ("   ... and healthy-game minutes 3+ lower", (s.inj_share >= 20)
                         & ((s.r_mpg - s.r_healthy_mpg) >= 3)),
                        ("minutes down 3+ (recent vs earlier)", s.d_min <= -3),
                        ("minutes up 3+", s.d_min >= 3),
                        ("FP/min up 0.10+ vs prior (hot)", s.d_fpm >= 0.10),
                        ("FP/min down 0.10+ vs prior (cold)", s.d_fpm <= -0.10),
                        ("TS% up 5+ points", s.d_ts >= 0.05),
                        ("moved to the bench", s.d_start <= -0.3),
                        ("season avg 5+ over last season", (s.s_fpg - s.ls_fpg) >= 5),
                        ("season avg 5+ under last season", (s.s_fpg - s.ls_fpg) <= -5),
                        ("recently traded", s.traded.astype(bool)),
                        ("rookie / second year", (s.rookie + s.second) > 0)]:
        print(f"  {label:52s} {100 * s[mask].fell.mean():4.0f}% fell (n={mask.sum():,})")


if __name__ == "__main__":
    main()
