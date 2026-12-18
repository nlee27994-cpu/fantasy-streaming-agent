"""Builds one row per (player, team game) with features known BEFORE tip-off
and the outcome of that game.

Leakage rules, enforced here:
- Every rolling stat uses only games strictly before the target game.
- The one thing taken from game day is WHO IS OUT: a rotation player missing
  from the box score. That is public before tip-off via the injury report
  (or a completed trade), so a real agent would know it too.
"""

from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

SEASONS = [2022, 2023, 2024, 2025, 2026]  # ESPN names seasons by the year they end
URL = ("https://github.com/sportsdataverse/sportsdataverse-data/releases/download/"
       "espn_nba_player_boxscores/player_box_{season}.parquet")

# ESPN standard head-to-head points scoring
FPTS = {"points": 1, "three_point_field_goals_made": 1, "field_goals_made": 2,
        "field_goals_attempted": -1, "free_throws_made": 1, "free_throws_attempted": -1,
        "rebounds": 1, "assists": 2, "steals": 4, "blocks": 4, "turnovers": -2}

ROTATION_MPG = 15      # a player this good being out counts as an absence
FRESH_GAMES = 3        # played in one of the team's last 3 games -> the absence is new


def download(folder: Path, seasons=SEASONS, refresh=()) -> None:
    """Fetch season files once; seasons in `refresh` (the one in progress) are
    fetched again every time."""
    folder.mkdir(parents=True, exist_ok=True)
    for s in seasons:
        path = folder / f"player_box_{s}.parquet"
        if s in refresh or not path.exists():
            path.write_bytes(urlopen(URL.format(season=s), timeout=120).read())


def pos_group(abbr) -> str:
    a = str(abbr or "").upper()
    if a.startswith("C") or a in {"F-C", "FC"}:
        return "C"
    if "G" in a and "F" not in a:
        return "G"
    if "F" in a and "G" not in a:
        return "F"
    return "W"  # G-F swingmen


def overlap(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if "W" in (a, b) and "C" not in (a, b):
        return 1.0  # wings overlap both guards and forwards
    return 0.5


def load(folder: Path, seasons=SEASONS) -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(folder / f"player_box_{s}.parquet") for s in seasons)
    df = df[df.season_type == 2].copy()
    for col in FPTS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    df["fpts"] = sum(df[c] * w for c, w in FPTS.items())
    # usage: possessions a player ends (shots, trips to the line, turnovers)
    df["usg"] = df.field_goals_attempted + 0.44 * df.free_throws_attempted + df.turnovers
    df["dnp"] = df["did_not_play"].fillna(False).astype(bool)
    reason = df["reason"].fillna("").str.upper()
    # In the box but out for a non-coaching reason counts as absent, not "available"
    df["out_listed"] = df["dnp"] & ~reason.str.contains("COACH")
    df["available"] = ~df["out_listed"]
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["pos"] = df["athlete_position_abbreviation"].map(pos_group)
    df["home"] = (df["home_away"] == "home").astype(int)
    return df[["season", "game_id", "game_date", "team_id", "opponent_team_id", "home",
               "athlete_id", "athlete_display_name", "pos", "minutes", "fpts", "usg",
               "starter", "dnp", "available"]].assign(upcoming=False)


def _game_context(df: pd.DataFrame) -> pd.DataFrame:
    """Per team game, known before tip-off: the opponent's fantasy points
    allowed over its previous 10 games (vs. the league's average to date),
    days of rest, and home/away."""
    tg = (df.groupby(["season", "game_id", "team_id", "opponent_team_id", "home", "game_date"])
            ["fpts"].sum().reset_index(name="scored"))
    allowed = tg.rename(columns={"team_id": "defense", "scored": "allowed"})[
        ["season", "game_id", "defense", "game_date", "allowed"]].sort_values("game_date")
    allowed["opp_allowed_l10"] = (allowed.groupby(["season", "defense"])["allowed"]
                                  .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean()))
    # league average using only earlier dates
    daily = allowed.groupby(["season", "game_date"])["allowed"].agg(["sum", "count"])
    cum = daily.groupby(level=0).cumsum().groupby(level=0).shift(1)
    league = (cum["sum"] / cum["count"]).rename("league_to_date").reset_index()
    allowed = allowed.merge(league, on=["season", "game_date"], how="left")
    allowed["opp_defense"] = allowed["opp_allowed_l10"] / allowed["league_to_date"]
    tg = tg.sort_values("game_date")
    tg["rest_days"] = (tg.groupby(["season", "team_id"])["game_date"].diff().dt.days
                       .fillna(3).clip(upper=4))
    ctx = tg.merge(allowed[["season", "game_id", "defense", "opp_defense"]],
                   left_on=["season", "game_id", "opponent_team_id"],
                   right_on=["season", "game_id", "defense"], how="left")
    return ctx[["season", "game_id", "team_id", "home", "rest_days", "opp_defense"]]


EWM_HALFLIVES = (2, 4, 8, 16)

# Fantasy points per minute: half-life 20 games, shrunk toward last season's
# rate by 100 phantom minutes (best of 85 settings, backtest/rate_weights.py)
RATE_HALF_LIFE, RATE_K, LAST_SEASON_MIN = 20, 100, 300
POSITION_RATE = {"C": 1.138, "F": 0.938, "G": 0.954, "W": 0.95}  # 2021-25 averages


def decayed_sums(x: np.ndarray, groups: np.ndarray, h) -> np.ndarray:
    """Per group, the sum of EARLIER values weighted 0.5**(games ago / h)."""
    from scipy.signal import lfilter

    lam = 1.0 if h is None else 0.5 ** (1.0 / h)
    out = np.empty(len(x), dtype=float)
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1, len(x)]
    for a, b in zip(starts[:-1], starts[1:]):
        incl = lfilter([1.0], [1.0, -lam], x[a:b])  # S_t = lam*S_(t-1) + x_t
        out[a:b] = np.r_[0.0, incl[:-1]]
    return out


def last_season_rates(df: pd.DataFrame) -> pd.DataFrame:
    """(season, athlete_id, last_rate): his FP/min over the PREVIOUS season,
    if he played 300+ minutes in it."""
    played = df[df.available & ~df.dnp & (df.minutes > 0)]
    s = played.groupby(["season", "athlete_id"]).agg(f=("fpts", "sum"), m=("minutes", "sum"))
    r = (s.f / s.m).where(s.m >= LAST_SEASON_MIN).dropna().rename("last_rate").reset_index()
    return r.assign(season=r.season + 1)


def _player_history(df: pd.DataFrame, last_rates: pd.DataFrame) -> pd.DataFrame:
    """Per-player stats over his own earlier appearances this season (any
    team). shift(1) keeps the target game out of its own features."""
    # An "upcoming" row (the live agent's not-yet-played game) has no stats of
    # its own; keeping it here lets shift(1) give it every game before it.
    played = df[(df.available & ~df.dnp & (df.minutes > 0)) | df.upcoming]
    played = played.sort_values(["athlete_id", "game_date"])
    g = played.groupby(["season", "athlete_id"])
    out = played[["season", "athlete_id", "game_id"]].copy()
    for k in (3, 7, 15):
        out[f"min_l{k}"] = g["minutes"].transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
        out[f"fpts_l{k}"] = g["fpts"].transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
    for h in EWM_HALFLIVES:
        out[f"fpts_ewm{h}"] = g["fpts"].transform(lambda s: s.shift(1).ewm(halflife=h).mean())
        out[f"min_ewm{h}"] = g["minutes"].transform(lambda s: s.shift(1).ewm(halflife=h).mean())
    out["usg_l15"] = g["usg"].transform(lambda s: s.shift(1).rolling(15, min_periods=1).mean())
    out["min_szn"] = g["minutes"].transform(lambda s: s.shift(1).expanding().mean())
    out["fpts_szn"] = g["fpts"].transform(lambda s: s.shift(1).expanding().mean())
    out["min_total"] = g["minutes"].transform(lambda s: s.shift(1).expanding().sum())
    out["fpts_sd"] = g["fpts"].transform(lambda s: s.shift(1).expanding().std())
    out["apps"] = g.cumcount()  # appearances before this one
    key = (played.season.astype(np.int64) * 10_000_000 + played.athlete_id.astype(np.int64)).to_numpy()
    sf = decayed_sums(played.fpts.to_numpy(float), key, RATE_HALF_LIFE)
    sm = decayed_sums(played.minutes.to_numpy(float), key, RATE_HALF_LIFE)
    lr = played[["season", "athlete_id"]].merge(last_rates, on=["season", "athlete_id"],
                                                how="left").last_rate.to_numpy()
    out["last_rate"] = lr
    prior = np.where(np.isnan(lr), played.pos.map(POSITION_RATE).fillna(0.95).to_numpy(), lr)
    out["fpm_rate"] = (sf + RATE_K * prior) / (sm + RATE_K)
    return out


def _week_targets(df: pd.DataFrame) -> pd.DataFrame:
    """For each player-game: his actual fantasy points over the 7 days starting
    that day (0 for games he missed) and his team's games in that window.
    These are OUTCOMES, used only for scoring, never as model inputs."""
    played = df[df.available].sort_values("game_date")
    out = []
    for (season, pid), g in played.groupby(["season", "athlete_id"]):
        d = g.game_date.to_numpy()
        f = np.cumsum(np.r_[0, g.fpts.to_numpy()])
        end = np.searchsorted(d, d + np.timedelta64(7, "D"), side="left")
        start = np.arange(len(d))
        out.append(pd.DataFrame({"season": season, "athlete_id": pid,
                                 "game_id": g.game_id.to_numpy(),
                                 "week_fpts": f[end] - f[start]}))
    wk = pd.concat(out)
    team_games = df.drop_duplicates(["season", "team_id", "game_id"])[
        ["season", "team_id", "game_id", "game_date"]].sort_values("game_date")
    counts = []
    for (season, team), g in team_games.groupby(["season", "team_id"]):
        d = g.game_date.to_numpy()
        end = np.searchsorted(d, d + np.timedelta64(7, "D"), side="left")
        counts.append(pd.DataFrame({"season": season, "team_id": team,
                                    "game_id": g.game_id.to_numpy(),
                                    "week_games": end - np.arange(len(d))}))
    return wk, pd.concat(counts)


def build(df: pd.DataFrame, last_rates: pd.DataFrame | None = None) -> pd.DataFrame:
    """last_rates: previous-season FP/min per player; computed from `df` when
    it holds the earlier seasons (the backtest), passed in by the live agent."""
    if last_rates is None:
        last_rates = last_season_rates(df)
    rows = []
    for (season, team), tg in df.groupby(["season", "team_id"]):
        games = tg.drop_duplicates("game_id").sort_values("game_date")["game_id"].tolist()
        avail = tg[tg.available]
        piv = lambda col: avail.pivot_table(index="game_id", columns="athlete_id", values=col,
                                            aggfunc="sum").reindex(games)
        mins, fp, us = piv("minutes"), piv("fpts"), piv("usg")
        players = list(mins.columns)
        posmap = tg.drop_duplicates("athlete_id").set_index("athlete_id")["pos"]
        P = [posmap.get(p, "W") for p in players]
        OV = np.array([[overlap(a, b) for b in P] for a in P])
        M, F = mins.to_numpy(), fp.to_numpy()
        AV = ~np.isnan(M)                       # available that night
        PL = AV & (np.nan_to_num(M) > 0)        # actually played
        # reference minutes/usage: mean of the last 10 earlier team games he was available
        ref = mins.shift(1).rolling(10, min_periods=3).mean().to_numpy()
        uref = us.shift(1).rolling(10, min_periods=3).mean().to_numpy()
        seen_recently = (mins.notna().shift(1).rolling(FRESH_GAMES, min_periods=1).max()
                         .fillna(0).to_numpy() > 0)
        missed_recently = mins.isna().shift(1).rolling(FRESH_GAMES, min_periods=1).sum().fillna(0).to_numpy()
        last_seen = mins.notna().shift(1).rolling(20, min_periods=1).max().fillna(0).to_numpy() > 0

        for i, gid in enumerate(games):
            if i < 5:
                continue
            r, u = np.nan_to_num(ref[i]), np.nan_to_num(uref[i])
            here = AV[i]
            rotation = r >= ROTATION_MPG
            absent = np.where(rotation & ~here & last_seen[i])[0]
            fresh = [a for a in absent if seen_recently[i, a]]
            returning = np.where(rotation & here & (missed_recently[i] >= 2))[0]
            avail_idx = np.where(here)[0]
            order = avail_idx[np.argsort(-r[avail_idx])]
            depth = {p: k + 1 for k, p in enumerate(order)}
            for p in avail_idx:
                f = {"season": season, "game_id": gid, "team_id": team, "athlete_id": players[p],
                     "team_ref_min": ref[i, p], "n_absent": len(absent),
                     "vac_fresh": 0.0, "vac_fresh_pos": 0.0, "vac_long": 0.0,
                     "ret_min": 0.0, "ret_min_pos": 0.0, "redist_min": 0.0, "redist_usg": 0.0,
                     "ret_redist_min": 0.0, "wowy_fresh": 0.0, "wowy_n": 0.0,
                     "depth_rank": depth[p], "self_returning": p in returning}
                for a in absent:
                    if a in fresh:
                        f["vac_fresh"] += r[a]
                        f["vac_fresh_pos"] += r[a] * OV[p, a]
                        # DFS-style redistribution: his share of the absent player's
                        # minutes/usage is his minutes x positional fit over the team's
                        w = r[avail_idx] * OV[avail_idx, a]
                        share = (r[p] * OV[p, a] / w.sum()) if w.sum() > 0 else 0.0
                        f["redist_min"] += r[a] * share
                        f["redist_usg"] += u[a] * share
                        # with/without: his points in earlier games without a vs with a
                        mine = PL[:i, p]
                        wo, wi = mine & ~AV[:i, a], mine & PL[:i, a]
                        if wo.sum() and wi.sum():
                            k = wo.sum() / (wo.sum() + 4.0)   # shrink small samples to 0
                            f["wowy_fresh"] += k * (np.nanmean(F[:i, p][wo]) - np.nanmean(F[:i, p][wi]))
                            f["wowy_n"] += wo.sum()
                    else:
                        f["vac_long"] += r[a]
                for a in returning:
                    if a == p:
                        continue
                    f["ret_min"] += r[a]
                    f["ret_min_pos"] += r[a] * OV[p, a]
                    w = r[avail_idx] * OV[avail_idx, a]
                    f["ret_redist_min"] += r[a] * (r[p] * OV[p, a] / w.sum() if w.sum() else 0.0)
                rows.append(f)
    feats = pd.DataFrame(rows)

    hist = _player_history(df, last_rates)
    target = df[df.available][["season", "game_id", "athlete_id", "athlete_display_name",
                               "pos", "minutes", "fpts", "game_date"]]
    out = feats.merge(target, on=["season", "game_id", "athlete_id"], how="inner")
    out = out.merge(hist, on=["season", "athlete_id", "game_id"], how="left")
    out = out.merge(_game_context(df), on=["season", "game_id", "team_id"], how="left")
    wk, wg = _week_targets(df)
    out = out.merge(wk, on=["season", "athlete_id", "game_id"], how="left")
    out = out.merge(wg, on=["season", "team_id", "game_id"], how="left")
    # Available but DNP-coach: no appearance row in history; carry his last values
    out = out.sort_values(["athlete_id", "game_date"])
    cols = [c for c in hist.columns if c not in ("season", "athlete_id", "game_id")]
    out[cols] = out.groupby(["season", "athlete_id"])[cols].ffill()
    out = out[out["apps"] >= 5].copy()
    out["pos_C"] = (out.pos == "C").astype(int)
    out["pos_G"] = (out.pos == "G").astype(int)
    out["pos_F"] = (out.pos == "F").astype(int)
    out["fpm_szn"] = out.fpts_szn / out.min_szn.clip(lower=1)
    out["fpm_l15"] = out.fpts_l15 / out.min_l15.clip(lower=1)
    out["usg_per_min"] = out.usg_l15 / out.min_l15.clip(lower=1)
    return out.reset_index(drop=True)
