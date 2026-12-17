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


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for s in SEASONS:
        path = folder / f"player_box_{s}.parquet"
        if not path.exists():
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


def load(folder: Path) -> pd.DataFrame:
    df = pd.concat(pd.read_parquet(folder / f"player_box_{s}.parquet") for s in SEASONS)
    df = df[df.season_type == 2].copy()
    for col in FPTS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
    df["fpts"] = sum(df[c] * w for c, w in FPTS.items())
    df["dnp"] = df["did_not_play"].fillna(False).astype(bool)
    reason = df["reason"].fillna("").str.upper()
    # In the box but out for a non-coaching reason counts as absent, not "available"
    df["out_listed"] = df["dnp"] & ~reason.str.contains("COACH")
    df["available"] = ~df["out_listed"]
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["pos"] = df["athlete_position_abbreviation"].map(pos_group)
    df["home"] = (df["home_away"] == "home").astype(int)
    return df[["season", "game_id", "game_date", "team_id", "opponent_team_id", "home",
               "athlete_id", "athlete_display_name", "pos", "minutes", "fpts", "starter",
               "dnp", "available"]]


def _game_context(df: pd.DataFrame) -> pd.DataFrame:
    """Per team game, known before tip-off: the opponent's fantasy points
    allowed over its previous 10 games (vs. league average), days of rest,
    and home/away."""
    tg = (df.groupby(["season", "game_id", "team_id", "opponent_team_id", "home", "game_date"])
            ["fpts"].sum().reset_index(name="scored"))
    allowed = tg.rename(columns={"team_id": "defense", "opponent_team_id": "offense",
                                 "scored": "allowed"})[["season", "game_id", "defense",
                                                         "game_date", "allowed"]]
    allowed = allowed.sort_values("game_date")
    allowed["opp_allowed_l10"] = (allowed.groupby(["season", "defense"])["allowed"]
                                  .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean()))
    league = allowed.groupby("season")["allowed"].transform("mean")
    allowed["opp_defense"] = allowed["opp_allowed_l10"] / league  # >1: generous defense
    tg = tg.sort_values("game_date")
    tg["rest_days"] = (tg.groupby(["season", "team_id"])["game_date"].diff().dt.days
                       .fillna(3).clip(upper=4))
    ctx = tg.merge(allowed[["season", "game_id", "defense", "opp_defense"]],
                   left_on=["season", "game_id", "opponent_team_id"],
                   right_on=["season", "game_id", "defense"], how="left")
    return ctx[["season", "game_id", "team_id", "home", "rest_days", "opp_defense"]]


def _player_history(df: pd.DataFrame) -> pd.DataFrame:
    """Per-player rolling stats over his own earlier appearances this season
    (any team). shift(1) keeps the target game out of its own features."""
    played = df[df.available & ~df.dnp & (df.minutes > 0)].sort_values(["athlete_id", "game_date"])
    g = played.groupby(["season", "athlete_id"])
    out = played[["season", "athlete_id", "game_id"]].copy()
    for k in (3, 7, 15):
        out[f"min_l{k}"] = g["minutes"].transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
        out[f"fpts_l{k}"] = g["fpts"].transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
    out["min_szn"] = g["minutes"].transform(lambda s: s.shift(1).expanding().mean())
    out["fpts_szn"] = g["fpts"].transform(lambda s: s.shift(1).expanding().mean())
    out["apps"] = g.cumcount()  # appearances before this one
    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (season, team), tg in df.groupby(["season", "team_id"]):
        games = tg.drop_duplicates("game_id").sort_values("game_date")["game_id"].tolist()
        # minutes matrix: team game x player; NaN = not available for this team that night
        avail = tg[tg.available]
        mins = avail.pivot_table(index="game_id", columns="athlete_id", values="minutes",
                                 aggfunc="sum").reindex(games)
        pos = tg.drop_duplicates("athlete_id").set_index("athlete_id")["pos"]
        played = mins.fillna(0) > 0
        # Each player's reference minutes for this team: mean of his last 10 team games
        # in which he was available, using only earlier games.
        ref = mins.shift(1).rolling(10, min_periods=3).mean()
        seen_recently = mins.notna().shift(1).rolling(FRESH_GAMES, min_periods=1).max().fillna(0) > 0
        missed_recently = mins.isna().shift(1).rolling(FRESH_GAMES, min_periods=1).sum().fillna(0)
        last_seen = mins.notna().shift(1).rolling(20, min_periods=1).max().fillna(0) > 0

        for i, gid in enumerate(games):
            if i < 5:
                continue
            here = mins.loc[gid]
            r = ref.loc[gid]
            rotation = r[r >= ROTATION_MPG].index
            absent = [p for p in rotation if pd.isna(here.get(p)) and last_seen.loc[gid, p]]
            returning = [p for p in rotation if not pd.isna(here.get(p))
                         and missed_recently.loc[gid, p] >= 2]
            for p in here.dropna().index:
                pg = pos.get(p, "W")
                f = {"season": season, "game_id": gid, "team_id": team, "athlete_id": p,
                     "team_ref_min": r.get(p, np.nan),
                     "vac_fresh": 0.0, "vac_fresh_pos": 0.0, "vac_long": 0.0,
                     "ret_min": 0.0, "ret_min_pos": 0.0, "n_absent": len(absent)}
                for a in absent:
                    w = r[a] * overlap(pg, pos.get(a, "W"))
                    if seen_recently.loc[gid, a]:
                        f["vac_fresh"] += r[a]
                        f["vac_fresh_pos"] += w
                    else:
                        f["vac_long"] += r[a]
                for a in returning:
                    if a == p:
                        continue
                    f["ret_min"] += r[a]
                    f["ret_min_pos"] += r[a] * overlap(pg, pos.get(a, "W"))
                # depth: rank by reference minutes among those available tonight
                avail_ref = r[here.dropna().index].sort_values(ascending=False)
                f["depth_rank"] = int(list(avail_ref.index).index(p)) + 1 if p in avail_ref.index else 15
                f["self_returning"] = p in returning
                rows.append(f)
    feats = pd.DataFrame(rows)

    hist = _player_history(df)
    target = df[df.available][["season", "game_id", "athlete_id", "athlete_display_name",
                               "pos", "minutes", "fpts", "game_date"]]
    out = feats.merge(target, on=["season", "game_id", "athlete_id"], how="inner")
    out = out.merge(hist, on=["season", "athlete_id", "game_id"], how="left")
    out = out.merge(_game_context(df), on=["season", "game_id", "team_id"], how="left")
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
    return out.reset_index(drop=True)
