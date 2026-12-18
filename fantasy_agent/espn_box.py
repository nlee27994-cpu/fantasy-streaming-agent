"""Fill in the newest NBA box scores straight from ESPN.

The season file the model reads (sportsdataverse) can lag a day or more, so a
breakout last night would be missed. This fetches every finished game since
that file's last date from ESPN's public scoreboard/summary endpoints and
turns it into rows with the file's own columns.
"""

import json
from datetime import date, datetime, timedelta
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
STAT_KEYS = {  # ESPN summary key -> box-file column(s)
    "minutes": ["minutes"],
    "points": ["points"],
    "fieldGoalsMade-fieldGoalsAttempted": ["field_goals_made", "field_goals_attempted"],
    "threePointFieldGoalsMade-threePointFieldGoalsAttempted":
        ["three_point_field_goals_made", "three_point_field_goals_attempted"],
    "freeThrowsMade-freeThrowsAttempted": ["free_throws_made", "free_throws_attempted"],
    "rebounds": ["rebounds"], "assists": ["assists"], "turnovers": ["turnovers"],
    "steals": ["steals"], "blocks": ["blocks"],
    "offensiveRebounds": ["offensive_rebounds"], "defensiveRebounds": ["defensive_rebounds"],
    "fouls": ["fouls"],
}


def _get(url: str) -> dict:
    req = Request(url, headers={"User-Agent": "fantasy-streaming-agent"})
    return json.loads(urlopen(req, timeout=30).read())


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def parse_summary(d: dict) -> list[dict]:
    """One ESPN game summary -> rows shaped like the season box-score file."""
    comp = d["header"]["competitions"][0]
    season = d["header"]["season"]
    when = datetime.fromisoformat(comp["date"].replace("Z", "+00:00")).astimezone(EASTERN)
    teams = {t["team"]["id"]: t for t in comp["competitors"]}
    rows = []
    for side in d["boxscore"]["players"]:
        tid = side["team"]["id"]
        opp = next(i for i in teams if i != tid)
        for block in side["statistics"]:
            keys = block.get("keys") or []
            for a in block.get("athletes", []):
                ath = a["athlete"]
                r = {
                    "game_id": int(d["header"]["id"]), "season": int(season["year"]),
                    "season_type": int(season["type"]), "game_date": when.date(),
                    "athlete_id": int(ath["id"]), "athlete_display_name": ath["displayName"],
                    "athlete_position_abbreviation": (ath.get("position") or {}).get("abbreviation"),
                    "team_id": int(tid), "team_abbreviation": side["team"]["abbreviation"],
                    "opponent_team_id": int(opp), "home_away": teams[tid]["homeAway"],
                    "starter": bool(a.get("starter")), "did_not_play": bool(a.get("didNotPlay")),
                    "reason": a.get("reason"), "active": a.get("active"),
                }
                stats = a.get("stats") or []
                for key, val in zip(keys, stats):
                    cols = STAT_KEYS.get(key, [])
                    parts = val.split("-") if len(cols) == 2 else [val]
                    for col, part in zip(cols, parts):
                        r[col] = _num(part)
                for cols in STAT_KEYS.values():
                    for col in cols:
                        r.setdefault(col, float("nan") if col == "minutes" else 0.0)
                rows.append(r)
    return rows


def finished_games(day: date) -> list[str]:
    sb = _get(f"{SITE}/scoreboard?dates={day:%Y%m%d}")
    return [e["id"] for e in sb.get("events", [])
            if e.get("status", {}).get("type", {}).get("completed")
            and e.get("season", {}).get("type") == 2]


def recent_rows(after: date, through: date, known_ids: set) -> list[dict]:
    """Rows for finished regular-season games dated after `after` up to
    `through` (inclusive) that the season file doesn't have yet."""
    rows, day = [], after + timedelta(days=1)
    while day <= through:
        for gid in finished_games(day):
            if int(gid) not in known_ids:
                rows += parse_summary(_get(f"{SITE}/summary?event={gid}"))
        day += timedelta(days=1)
    return rows
