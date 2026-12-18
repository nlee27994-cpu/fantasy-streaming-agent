"""Per-game fantasy points from the backtested ensemble (boosted trees +
neural net + usage redistribution; see backtest/scenarios.py).

Each run:
  1. Download the five finished seasons (once; cached in data/) and this
     season's box scores through last night (every run).
  2. Train the ensemble on the finished seasons.
  3. Add one not-yet-played game for every team that plays on or after the
     planning date, with ESPN's OUT players marked absent, and build its
     features with exactly the backtest code, so live and tested inputs match.
  4. Predict that game for every player.

Only used for leagues on ESPN's default points scoring, the scoring the
model was trained on. Players with fewer than 5 games this season get no
projection and keep the older rule.
"""

from datetime import date, timedelta
from pathlib import Path

DEFAULT_POINTS = {"PTS": 1, "3PM": 1, "FGM": 2, "FGA": -1, "FTM": 1, "FTA": -1, "REB": 1,
                  "AST": 2, "STL": 4, "BLK": 4, "TO": -2}
# ESPN's box-score abbreviations -> the fantasy API's
ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "PHI": "PHL", "PHX": "PHO", "SA": "SAS",
        "UTAH": "UTA", "WSH": "WAS"}
OUT = {"OUT", "INJURY_RESERVE", "SUSPENSION"}
RECENT_TEAM_GAMES = 15  # box-score players seen this recently count as on the team


def default_points(scoring: dict) -> bool:
    weights = {k: v for k, v in (scoring.get("points") or {}).items() if v}
    return scoring.get("type") == "points" and weights == DEFAULT_POINTS


def upcoming_rows(box, data: dict, today: date):
    """One unplayed game per team: its next date on or after `today`."""
    import pandas as pd

    box = box.copy()
    box["abbr"] = box.team_abbreviation.replace(ABBR)
    team_ids = box.drop_duplicates("abbr").set_index("abbr").team_id.to_dict()
    played_through = {a: str(pd.Timestamp(d).date())
                      for a, d in box.groupby("abbr").game_date.max().items()}
    players = {str(p["id"]): p for p in data["rostered"] + data["free_agents"]}

    # who is on each team now: recent box-score players, moved by ESPN's pro_team
    box = box.sort_values("game_date")
    recent = []
    for team, g in box.groupby("team_id"):
        last_games = g.game_id.drop_duplicates().iloc[-RECENT_TEAM_GAMES:]
        recent.append(g[g.game_id.isin(last_games)])
    recent = pd.concat(recent).drop_duplicates("athlete_id", keep="last")

    rows = []  # game_id is the negative team id: never a real game
    for _, r in recent.iterrows():
        p = players.get(str(r.athlete_id))
        abbr = p["pro_team"] if p else r.abbr
        if abbr not in team_ids:
            continue  # free agent / unknown team
        # his team's next game: today or later, and after any game already in
        # the box scores (an evening run has tonight's finished games)
        dates = [d for d in data["schedule"].get(abbr, [])
                 if d >= today.isoformat() and d > played_through.get(abbr, "")]
        if not dates:
            continue
        rows.append({
            "season": int(r.season), "game_id": -int(team_ids[abbr]), "game_date": pd.Timestamp(dates[0]),
            "team_id": team_ids[abbr], "opponent_team_id": -1, "home": 0,
            "athlete_id": r.athlete_id, "athlete_display_name": r.athlete_display_name,
            "pos": r.pos, "minutes": 0.0, "fpts": 0.0, "usg": 0.0, "starter": False,
            "dnp": False, "available": not (p and p["injury_status"] in OUT), "upcoming": True,
        })
    return pd.DataFrame(rows)


def fill_from_espn(path: Path, today: date) -> int:
    """Append finished games the season file is missing (it can lag a day or
    more) straight from ESPN, through yesterday. Returns games added."""
    import pandas as pd

    from fantasy_agent.espn_box import recent_rows

    box = pd.read_parquet(path)
    last = pd.to_datetime(box.game_date).max().date()
    try:
        rows = recent_rows(last - timedelta(days=1), today,  # only finished games
                           set(box.game_id.astype(int)))
    except Exception as e:  # noqa: BLE001 - ESPN down: carry on with the file
        print(f"Couldn't fill recent games from ESPN ({type(e).__name__}: {e})")
        return 0
    if rows:
        new = pd.DataFrame(rows)
        new["game_date"] = new.game_date.astype(str)
        box["game_date"] = box.game_date.astype(str)
        pd.concat([box, new], ignore_index=True).to_parquet(path)
    games = len({r["game_id"] for r in rows})
    print(f"Season file ends {last}; added {games} finished games from ESPN through {today}")
    return games


def project(data: dict, cfg, folder: Path = Path("data")) -> dict[str, float]:
    """ESPN player id -> predicted fantasy points in his team's next game."""
    if not default_points(data["scoring"]):
        print("Ensemble skipped: it is trained on ESPN default points scoring only.")
        return {}
    import pandas as pd

    from backtest import features, models

    today = date.fromisoformat(data["today"])
    season = cfg.year
    features.download(folder, features.SEASONS + [season], refresh=(season,))
    fill_from_espn(folder / f"player_box_{season}.parquet", today)
    hist = features.load(folder)
    current = features.load(folder, [season])
    raw = pd.read_parquet(folder / f"player_box_{season}.parquet")
    raw = raw[raw.season_type == 2]
    box = current.merge(raw[["game_id", "athlete_id", "team_abbreviation"]].drop_duplicates(),
                        on=["game_id", "athlete_id"])
    box = box[box.game_date <= pd.Timestamp(today)]
    data["box_through"] = str(box.game_date.max().date())

    train = pd.read_parquet(folder / "features.parquet") if (folder / "features.parquet").exists() \
        else None
    if train is None:
        train = features.build(hist)
        train.to_parquet(folder / "features.parquet")
    train = train.dropna(subset=["fpts_l3", "fpts_l7", "fpts_szn", "min_l3", "min_szn"])
    model = models.Stack().fit(train)

    nxt = upcoming_rows(box, data, today)
    if nxt.empty:
        return {}
    live = pd.concat([current[current.game_date <= pd.Timestamp(today)], nxt], ignore_index=True)
    feats = features.build(live)
    feats = feats[feats.game_id < 0]
    feats = feats.dropna(subset=["fpts_l3", "fpts_l7", "fpts_szn", "min_l3", "min_szn"])
    if feats.empty:
        return {}
    pred = model.predict(feats)
    return {str(a): round(float(v), 2) for a, v in zip(feats.athlete_id, pred)}
