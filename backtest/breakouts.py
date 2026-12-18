"""Breakout tracker backtest: which signals tell a real breakout from a hot
streak or an injury fill-in?

Every 14 days of each season (2022-23 .. 2025-26), for EVERY player with
8+ games (all rookies included), using only games before that date:

  signals
    minutes: last 10 games vs. his earlier games / last season
    FP/min: recent rate, steadied (half-life 20 games, shrunk toward last
            season), vs. earlier; true shooting % and usage per minute
    role: share of recent games started, depth rank among available players
    injuries: how many rotation minutes were missing from his team in his
            recent games; his minutes in HEALTHY games only (no rotation
            teammate out); his minutes in games right after a same-position
            teammate came back; did he pass players in the rotation
    experience: rookie, second year

  outcome (scored only, never an input)
    his fantasy points per game over the next 60 days (6+ games)

A "real breakout" = over the next 60 days he scores 6+ FP/G above his
baseline (last season, or his first games this season for a rookie) and
20+ FP/G. Each variant ranks everyone by predicted next-60-days minus
baseline; we score its top 15 at every checkpoint.

    python -m backtest.breakouts
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from backtest import features

DATA = Path("data")
STEP, FUTURE = pd.Timedelta(days=14), pd.Timedelta(days=60)
RECENT = 10                  # "recent" = his last 10 games
HEALTHY_MISSING = 15         # healthy game: < 15 rotation minutes missing
TOP = 15
RATE_K = 100                 # phantom minutes when shrinking FP/min (rate_weights.py)


RAW_COLS = ["season", "season_type", "game_id", "game_date", "athlete_id", "athlete_display_name",
            "team_id", "minutes", "points", "field_goals_attempted", "free_throws_attempted",
            "turnovers", "starter", "did_not_play"]
CTX_COLS = ["game_id", "athlete_id", "vac_fresh", "vac_fresh_pos", "vac_long", "ret_min_pos",
            "depth_rank", "team_ref_min"]


def assemble(raw: pd.DataFrame, base: pd.DataFrame, ctx: pd.DataFrame,
             first_season: pd.Series | None = None) -> pd.DataFrame:
    """Played games + shooting stats + his team's injury context that night.
    raw: box-score file rows; base: features.load() rows; ctx: features.build()
    rows; first_season: athlete -> first season seen (for rookie status)."""
    raw = raw[(raw.season_type == 2) & ~raw.did_not_play.fillna(False).astype(bool)]
    base = base[base.available & ~base.dnp & (base.minutes > 0)]
    g = base.merge(raw[["game_id", "athlete_id", "points", "field_goals_attempted",
                        "free_throws_attempted"]].drop_duplicates(["game_id", "athlete_id"]),
                   on=["game_id", "athlete_id"], how="left")
    g = g.merge(ctx[CTX_COLS], on=["game_id", "athlete_id"], how="left")
    for c in ("vac_fresh", "vac_fresh_pos", "vac_long", "ret_min_pos"):
        g[c] = g[c].fillna(0.0)
    g["missing"] = g.vac_fresh + g.vac_long
    g["healthy"] = g.missing < HEALTHY_MISSING
    g["tsa"] = g.field_goals_attempted.fillna(0) + 0.44 * g.free_throws_attempted.fillna(0)
    g["starter"] = g.starter.fillna(False).astype(bool)
    if first_season is None:
        first_season = g.groupby("athlete_id").season.min()
    g["exp"] = g.season - g.athlete_id.map(first_season).fillna(g.season)  # 0 = rookie
    return g.sort_values(["athlete_id", "game_date"]).reset_index(drop=True)


def games() -> pd.DataFrame:
    raw = pd.concat(pd.read_parquet(DATA / f"player_box_{s}.parquet", columns=RAW_COLS)
                    for s in features.SEASONS)
    return assemble(raw, features.load(DATA), pd.read_parquet(DATA / "features.parquet",
                                                               columns=CTX_COLS))


def season_lines(g: pd.DataFrame) -> pd.DataFrame:
    s = g.groupby(["season", "athlete_id"]).agg(gp=("fpts", "size"), f=("fpts", "sum"),
                                                m=("minutes", "sum"))
    s["fpg"], s["mpg"], s["fpm"] = s.f / s.gp, s.m / s.gp, s.f / s.m.clip(lower=1)
    last = s[s.gp >= 20][["fpg", "mpg", "fpm"]].add_prefix("ls_").reset_index()
    last["season"] += 1
    return last


def snapshot(g: pd.DataFrame, cut: pd.Timestamp, season: int, last: pd.DataFrame) -> pd.DataFrame:
    """One row per player: signals from games before `cut`, outcome after."""
    sg = g[g.season == season]
    past, fut = sg[sg.game_date < cut], sg[(sg.game_date >= cut) & (sg.game_date < cut + FUTURE)]
    if past.empty:
        return pd.DataFrame()
    n = past.groupby("athlete_id").size()
    past = past[past.athlete_id.isin(n[n >= 8].index)]
    past = past.assign(k=past.groupby("athlete_id").cumcount(ascending=False))  # 0 = latest
    # after a trade only games with his current team count as recent: a new
    # team is a new role, not a slump from the old one
    past["cur"] = past.team_id == past.groupby("athlete_id").team_id.transform("last")
    is_rec = (past.k < RECENT) & past.cur
    rec, early = past[is_rec], past[~is_rec]
    traded = past.groupby("athlete_id").cur.agg(lambda c: not c.all())

    def agg(df, p):
        a = df.groupby("athlete_id").agg(gp=("fpts", "size"), f=("fpts", "sum"),
                                         m=("minutes", "sum"), pts=("points", "sum"),
                                         tsa=("tsa", "sum"), usg=("usg", "sum"),
                                         st=("starter", "mean"), depth=("depth_rank", "mean"),
                                         miss=("missing", "mean"))
        a["mpg"], a["fpg"] = a.m / a.gp, a.f / a.gp
        a["fpm"] = a.f / a.m.clip(lower=1)
        a["ts"] = a.pts / (2 * a.tsa).clip(lower=1)
        a["upm"] = a.usg / a.m.clip(lower=1)
        return a.add_prefix(p)

    r = agg(rec, "r_").join(agg(early, "e_"), how="left").join(agg(past, "s_"), how="left")
    # healthy-game minutes: recent vs earlier (minutes earned with the team whole)
    hr = rec[rec.healthy].groupby("athlete_id").minutes.agg(["mean", "size"])
    he = early[early.healthy].groupby("athlete_id").minutes.mean()
    r["r_healthy_mpg"] = hr["mean"].where(hr["size"] >= 3)
    r["e_healthy_mpg"] = he
    r["r_healthy_n"] = hr["size"]
    # minutes right after a same-position rotation teammate came back
    back = past[(past.ret_min_pos > 0) & (past.k < 2 * RECENT)].groupby("athlete_id").minutes.mean()
    r["return_mpg"] = back
    r["d_return"] = r.return_mpg - r.r_mpg
    # leapfrog: depth rank among available players, recent healthy vs earlier healthy
    dr = rec[rec.healthy].groupby("athlete_id").depth_rank.mean()
    de = early[early.healthy].groupby("athlete_id").depth_rank.mean()
    r["leapfrog"] = de - dr          # > 0 = moved up the rotation with the team whole
    r["traded"] = traded.reindex(r.index).fillna(False).astype(bool)
    info = past.groupby("athlete_id").agg(name=("athlete_display_name", "last"),
                                          team=("team_id", "last"), exp=("exp", "last"))
    r = r.join(info)
    r = r.reset_index().merge(last[last.season == season].drop(columns="season"),
                              on="athlete_id", how="left")
    # steadied recent FP/min: decay ~ half-life 20 shrunk toward last season (or early)
    prior = r.ls_fpm.fillna(r.e_fpm).fillna(r.s_fpm)
    r["fpm_steady"] = (r.r_f + 0.5 * r.e_f.fillna(0) + RATE_K * prior) / \
                      (r.r_m + 0.5 * r.e_m.fillna(0) + RATE_K)
    r["d_min"] = r.r_mpg - r.e_mpg
    r["d_min_healthy"] = r.r_healthy_mpg - r.e_healthy_mpg
    r["d_fpm"] = r.fpm_steady - prior
    r["d_ts"] = r.r_ts - r.e_ts
    r["d_upm"] = r.r_upm - r.e_upm
    r["d_start"] = r.r_st - r.e_st
    r["d_vs_last"] = r.r_fpg - r.ls_fpg
    r["inj_share"] = r.r_miss            # rotation minutes missing in his recent games
    r["rookie"] = ((r.exp == 0) & (season > 2022)).astype(int)
    r["second"] = ((r.exp == 1) & (season > 2023)).astype(int)
    r["rookie_flag"] = r.exp == 0   # live: anyone whose first season is this one
    # baseline he is breaking out from
    r["baseline"] = r.ls_fpg.where(r.ls_fpg.notna(), r.e_fpg)
    # outcome
    fo = fut.groupby("athlete_id").agg(fgp=("fpts", "size"), ffpg=("fpts", "mean"),
                                       fmpg=("minutes", "mean"),
                                       fhealthy=("healthy", "mean"), fmiss=("missing", "mean"))
    r = r.merge(fo, on="athlete_id", how="left")
    r["season"], r["cut"] = season, cut
    return r


SIGNALS = ["r_mpg", "e_mpg", "s_mpg", "r_fpg", "s_fpg", "e_fpg", "fpm_steady", "r_fpm", "e_fpm",
           "d_min", "d_fpm", "d_ts", "d_upm", "d_start", "r_st", "r_depth", "ls_fpg", "ls_mpg",
           "ls_fpm", "d_vs_last", "rookie", "second", "s_gp"]
INJURY = ["inj_share", "r_healthy_mpg", "d_min_healthy", "r_healthy_n", "return_mpg",
          "d_return", "leapfrog"]


# --- variants: each predicts FP/G over the next 60 days -----------------------

def v_season(r):
    return r.s_fpg


def v_hot(r):
    return r.r_fpg


def v_min_rate(r):
    return r.r_mpg * r.fpm_steady


def v_injury_aware(r, keep=0.5):
    """Minutes: trust what he plays with the team whole; minutes that only
    show up while teammates sit count `keep` (fit below)."""
    healthy = r.r_healthy_mpg
    base = r.e_healthy_mpg.fillna(r.e_mpg).fillna(r.r_mpg)
    absent_bonus = (r.r_mpg - healthy.fillna(r.r_mpg)).clip(lower=0)
    mins = np.where(healthy.notna(), healthy + keep * absent_bonus,
                    base + keep * (r.r_mpg - base))
    # a returning teammate already showed what happens: weight that evidence
    mins = np.where(r.return_mpg.notna(), 0.5 * mins + 0.5 * r.return_mpg, mins)
    return pd.Series(mins, index=r.index) * r.fpm_steady


def _groups(r):
    return (np.where(r.d_min > 0, "gain", "loss"),
            np.where(r.inj_share >= 20, "injury", "no injury"),
            np.where(r.rookie + r.second > 0, "young", "veteran"))


class Retention:
    """Minutes = earlier minutes + the share of his recent change that players
    like him kept over the following 60 days (gain/loss x injury-fueled or not
    x rookie-2nd year or veteran, learned on earlier seasons) x steadied FP/min."""

    def fit(self, r):
        r = r[(r.d_min.abs() >= 2) & r.e_mpg.notna() & ~r.traded.astype(bool)]
        kept = ((r.fmpg - r.e_mpg) / (r.r_mpg - r.e_mpg)).clip(-1, 2)
        self.share = kept.groupby(list(_groups(r))).median().to_dict()
        return self

    def __call__(self, r):
        keys = list(zip(*_groups(r)))
        share = np.array([self.share.get(k, 0.7) for k in keys])
        base = r.e_mpg.fillna(r.r_mpg).where(~r.traded.astype(bool), r.r_mpg)
        return (base + share * (r.r_mpg - base)) * r.fpm_steady


class Learned:
    def __init__(self, cols):
        self.cols = cols

    def fit(self, r):
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                               min_samples_leaf=40, random_state=0)
        self.m.fit(r[self.cols].astype(float), r.ffpg)
        return self

    def __call__(self, r):
        return pd.Series(self.m.predict(r[self.cols].astype(float)), index=r.index)


# --- scoring --------------------------------------------------------------

TASKS = {
    # vs. last season (or his first games, for a rookie): has he broken out?
    "breakout": ("baseline", 6),
    # vs. his season average so far: will he keep rising past what it shows?
    "rising": ("s_fpg", 5),
}


def score(snap: pd.DataFrame, pred: pd.Series, task: str) -> tuple[dict, pd.DataFrame]:
    """Rank everyone by predicted next-60-days minus the task's baseline;
    score the top 15 at each checkpoint."""
    col, need = TASKS[task]
    s = snap.assign(pred=pred.to_numpy(), gain_pred=pred.to_numpy() - snap[col].to_numpy(),
                    gain=snap.ffpg - snap[col])
    s["real"] = (s.gain >= need) & (s.ffpg >= 20)
    tops = s.sort_values("gain_pred", ascending=False).groupby("cut").head(TOP)
    moved = s[(s.r_fpg - s[col]).abs() >= 5]
    return ({"top-15 actual gain": tops.gain.mean(), "top-15 real %": 100 * tops.real.mean(),
             "real ones caught %": 100 * s[s.real].index.isin(tops.index).mean(),
             "MAE, movers": (moved.pred - moved.ffpg).abs().mean()},
            tops.groupby("cut").gain.mean())


def boot_diff(a: pd.Series, b: pd.Series, n=2000) -> str:
    d = (a - b).dropna().to_numpy()
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return f"{d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"


def history_snapshots(g: pd.DataFrame, last: pd.DataFrame, seasons) -> pd.DataFrame:
    snaps = []
    for season in seasons:
        sg = g[g.season == season]
        cut, end = sg.game_date.min() + pd.Timedelta(days=28), sg.game_date.max() - pd.Timedelta(days=30)
        while cut <= end:
            snaps.append(snapshot(g, cut, season, last))
            cut += STEP
    allr = pd.concat(snaps, ignore_index=True)
    return allr[(allr.fgp >= 6) & allr.baseline.notna()].reset_index(drop=True)


def main():
    g = games()
    last = season_lines(g)
    snaps = []
    for season in [2023, 2024, 2025, 2026]:
        sg = g[g.season == season]
        cut, end = sg.game_date.min() + pd.Timedelta(days=28), sg.game_date.max() - pd.Timedelta(days=30)
        while cut <= end:
            snaps.append(snapshot(g, cut, season, last))
            cut += STEP
    allr = pd.concat(snaps, ignore_index=True)
    allr = allr[(allr.fgp >= 6) & allr.baseline.notna()].reset_index(drop=True)
    allr.to_parquet(DATA / "breakout_snapshots.parquet")
    print(f"{len(allr):,} player-checkpoints, {allr.athlete_id.nunique():,} players, "
          f"{allr[allr.rookie == 1].athlete_id.nunique()} rookies\n")

    # fit the injury-aware 'keep' share on 2023 only, then hold it fixed
    fit = allr[allr.season == 2023]
    keep = min(np.linspace(0, 1, 11),
               key=lambda k: (v_injury_aware(fit, k) - fit.ffpg).abs().mean())
    print(f"Injury-aware: minutes seen only while teammates sit are worth {keep:.0%} going forward "
          "(fit on 2022-23)\n")

    test_seasons = [2024, 2025, 2026]
    rows, preds, per_cut = [], {}, {}
    for season in test_seasons:
        tr, te = allr[allr.season < season], allr[allr.season == season]
        variants = {
            "Season average (no breakouts)": v_season(te),
            "Hot hand (last 10 games)": v_hot(te),
            "Recent minutes x steadied FP/min": v_min_rate(te),
            "Injury-aware minutes x FP/min": v_injury_aware(te, keep),
            "Retention-weighted minutes x FP/min": Retention().fit(tr)(te),
            "Learned, no injury signals": Learned(SIGNALS).fit(tr)(te),
            "Learned, all signals": Learned(SIGNALS + INJURY).fit(tr)(te),
        }
        for name, p in variants.items():
            for task in TASKS:
                m, cuts = score(te, p, task)
                rows.append({"season": season, "task": task, "variant": name, **m})
                per_cut.setdefault((task, name), []).append(cuts)
            preds.setdefault(name, []).append(p)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    for task, title in (("breakout", "BREAKOUT: next 60 days vs last season (rookies: first games)"),
                        ("rising", "STILL RISING: next 60 days vs season average so far")):
        print(f"\n=== {title}; walk-forward 2023-24 .. 2025-26 ===")
        t = res[res.task == task].groupby("variant", sort=False).mean(numeric_only=True)
        base = pd.concat(per_cut[(task, "Hot hand (last 10 games)")])
        t["top-15 gain vs hot hand [95% CI]"] = [
            boot_diff(pd.concat(per_cut[(task, v)]), base) for v in t.index]
        print(t.drop(columns="season").round(2).to_string())

    test = allr[allr.season.isin(test_seasons)]
    for k in preds:
        test = test.assign(**{k: pd.concat(preds[k]).to_numpy()})
    test.to_parquet(DATA / "breakout_predictions.parquet")
    case_studies(test, list(preds))

    # injury question: minutes gained while a teammate sat -> kept after he returned?
    print("\n=== When the injured teammate comes back ===")
    inj = allr[(allr.d_min >= 5) & (allr.inj_share >= 20)]
    print(f"{len(inj):,} cases: recent minutes up 5+ while 20+ rotation minutes were missing")
    full = inj[inj.inj_share - inj.fmiss >= 15]          # those teammates came back
    kept = ((full.fmpg - full.e_mpg) / (full.r_mpg - full.e_mpg)).clip(-1, 2)
    print(f"  {len(full)} where the missing teammates came back (15+ fewer minutes missing "
          f"over the next 60 days): kept {kept.median():.0%} of the minutes gain (median)")
    keep_fpm = (full.ffpg / full.fmpg.clip(lower=1)) - full.e_fpm
    print(f"  FP/min after they returned vs. before the absences: {keep_fpm.median():+.3f}")
    for label, mask in [("leapfrogged in healthy games", full.leapfrog >= 1),
                        ("did not", full.leapfrog < 1),
                        ("FP/min also up 0.1+", full.d_fpm >= 0.1),
                        ("FP/min not up", full.d_fpm < 0.1),
                        ("rookie / second year", (full.rookie + full.second) > 0),
                        ("veteran (3rd year+)", (full.rookie + full.second) == 0),
                        ("healthy-game minutes up 3+", full.d_min_healthy >= 3),
                        ("healthy-game minutes not up", full.d_min_healthy < 3),
                        ("started most recent games", full.r_st >= 0.5),
                        ("came off the bench", full.r_st < 0.5)]:
        k = kept[mask]
        print(f"  {label:32s} kept {k.median():.0%} (n={mask.sum()})")


CASES = [("Jalen Johnson", 2024), ("Nickeil Alexander-Walker", 2026), ("Dyson Daniels", 2025),
         ("Ryan Rollins", 2026), ("Reed Sheppard", 2026), ("Christian Braun", 2025),
         ("Coby White", 2024), ("Ajay Mitchell", 2026), ("Matas Buzelis", 2026),
         ("Neemias Queta", 2026), ("Jaylon Tyson", 2026), ("Cam Spencer", 2026),
         ("Ayo Dosunmu", 2024), ("Dalano Banton", 2024), ("Gui Santos", 2026),
         ("Leonard Miller", 2026)]


def case_studies(test: pd.DataFrame, variants: list[str]) -> None:
    """When did each variant first put him in its top 25 (vs. last season)?"""
    print("\n=== Case studies: first checkpoint in each variant's top 25 (breakout task) ===")
    rows = []
    for name, season in CASES:
        t = test[test.season == season]
        me = t[t.name == name]
        if me.empty:
            continue
        row = {"player": f"{name} ({season - 1}-{str(season)[2:]})",
               "last szn": round(me.ls_fpg.iloc[0], 1) if me.ls_fpg.notna().any() else "rookie",
               "next 60d at 1st check": round(me.sort_values("cut").ffpg.iloc[0], 1)}
        for v in variants:
            gain = t[v] - t.baseline
            top = t.assign(g=gain).sort_values("g", ascending=False).groupby("cut").head(25)
            hit = top[top.name == name].cut
            row[v] = hit.min().strftime("%b %d") if len(hit) else "never"
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
