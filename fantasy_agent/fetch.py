"""Pulls everything the analysis needs from ESPN and flattens it into plain,
JSON-friendly dicts, so the analysis never touches the ESPN library directly
(and can be tested from a saved snapshot)."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from espn_api.basketball import League
from espn_api.basketball.constant import PRO_TEAM_MAP, STATS_MAP
from espn_api.basketball.player import Player
from espn_api.requests.espn_requests import ESPNAccessDenied

from .config import Config

WINDOWS = ("total", "last_7", "last_15", "last_30", "projected")
REAL_POSITIONS = ("PG", "SG", "SF", "PF", "C")
EASTERN = ZoneInfo("America/New_York")  # NBA schedule days are Eastern


def _num(v):
    return float(v) if isinstance(v, (int, float)) else None


def normalize_player(p, year: int, fantasy_team: str | None = None) -> dict:
    stats = {}
    for window in WINDOWS:
        s = p.stats.get(f"{year}_{window}")
        if not s or not s.get("avg"):
            continue
        avg = {k: _num(v) for k, v in s["avg"].items() if _num(v) is not None}
        total = s.get("total") or {}
        stats[window] = {
            "avg": avg,
            "gp": _num(total.get("GP")) or 0.0,
            "fpts": s.get("applied_avg", 0.0),
        }
    return {
        "id": p.playerId,
        "name": p.name,
        "pro_team": p.proTeam,
        "positions": [s for s in p.eligibleSlots if s in REAL_POSITIONS] or [p.position],
        "injury_status": p.injuryStatus or "ACTIVE",
        "fantasy_team": fantasy_team,
        "lineup_slot": p.lineupSlot,
        "stats": stats,
    }


def _scoring(league: League) -> dict:
    raw = league.settings._raw_scoring_settings
    scoring_type = league.settings.scoring_type or ""
    items = raw.get("scoringItems", [])
    cats, reverse, points = [], [], {}
    for item in items:
        name = STATS_MAP.get(str(item.get("statId")))
        if not name:
            continue
        cats.append(name)
        if item.get("isReverseItem"):
            reverse.append(name)
        if "points" in item:
            points[name] = item["points"]
    return {
        "type": "points" if "POINTS" in scoring_type else "categories",
        "espn_type": scoring_type,
        "categories": cats,
        "reverse": reverse,
        "points": points,
    }


def _schedule(league: League) -> dict:
    """NBA team abbreviation -> sorted list of game dates (ISO strings)."""
    out = {}
    for pro_id, periods in (league.pro_schedule or {}).items():
        abbrev = PRO_TEAM_MAP.get(int(pro_id))
        days = set()
        for games in periods.values():
            for g in games:
                ts = datetime.fromtimestamp(g["date"] / 1000, tz=timezone.utc)
                days.add(ts.astimezone(EASTERN).date().isoformat())
        out[abbrev] = sorted(days)
    return out


def period_dates(league: League) -> dict[int, str]:
    """ESPN scoring period (one per day) -> its Eastern date, from game times."""
    out = {}
    for periods in (league.pro_schedule or {}).values():
        for period, games in periods.items():
            for g in games:
                ts = datetime.fromtimestamp(g["date"] / 1000, tz=timezone.utc)
                out.setdefault(int(period), ts.astimezone(EASTERN).date().isoformat())
    return out


def planning_period(current: int, dates: dict[int, str], plan_day: str) -> int:
    """The scoring period whose rosters apply on `plan_day`: that day's
    period, or the next one with games. Never earlier than ESPN's current one."""
    later = [p for p, d in dates.items() if d >= plan_day]
    return max(current, min(later)) if later else current


def rosters_for_period(league: League, period: int) -> dict[int, list]:
    """Team id -> its roster (Player objects) for one scoring period. Adds and
    drops made after a day's games lock show up only in the next period."""
    data = league.espn_request.league_get(params={"view": "mRoster", "scoringPeriodId": period})
    return {t["id"]: [Player(e, league.year, league.pro_schedule)
                      for e in t.get("roster", {}).get("entries", [])]
            for t in data.get("teams", [])}


def fetch_news(league: League, player_ids: list[int], limit: int = 3) -> dict:
    """Player id -> latest few ESPN headlines. Best effort: news is a bonus."""
    news = {}
    for pid in player_ids:
        try:
            p = league.player_info(playerId=pid, include_news=True)
            items = p.news if p and isinstance(p.news, list) else []
            news[pid] = [
                {"published": n["published"], "headline": n["headline"]} for n in items[:limit]
            ]
        except Exception:  # noqa: BLE001 - a missing headline must not stop the report
            news[pid] = []
    return news


def _slot_counts(league: League) -> dict | None:
    """Lineup slot id -> how many each team has, from league settings."""
    try:
        data = league.espn_request.league_get(params={"view": "mSettings"})
        return {str(k): int(v) for k, v in data["settings"]["rosterSettings"]["lineupSlotCounts"].items()}
    except Exception:  # noqa: BLE001 - unknown is fine; the report says so
        return None


def _ir_slots(counts: dict | None) -> int | None:
    """IR is lineup slot 13."""
    return None if counts is None else counts.get("13", 0)


def _starting_slots(counts: dict | None) -> int | None:
    """Slots whose points count: everything but bench (12) and IR (13)."""
    return None if counts is None else sum(v for k, v in counts.items() if k not in {"12", "13"})


def fetch_matchup(league: League, team_id: int) -> dict | None:
    """This matchup period: opponent and both scores so far."""
    try:
        for b in league.box_scores():
            home = getattr(b.home_team, "team_id", b.home_team)
            away = getattr(b.away_team, "team_id", b.away_team)
            if team_id not in (home, away):
                continue
            mine_home = home == team_id
            opp = b.away_team if mine_home else b.home_team
            return {
                "period": league.currentMatchupPeriod,
                "opponent": getattr(opp, "team_name", None) if opp else None,
                "my_score": b.home_score if mine_home else b.away_score,
                "opp_score": b.away_score if mine_home else b.home_score,
                "espn_my_projected": b.home_projected if mine_home else b.away_projected,
                "espn_opp_projected": b.away_projected if mine_home else b.home_projected,
            }
    except Exception as e:  # noqa: BLE001 - the matchup is a bonus section
        print(f"Couldn't read the matchup ({type(e).__name__}: {e})")
    return None


def fetch_league_data(cfg: Config, as_of: str | None = None) -> tuple[League, dict]:
    try:
        league = League(
            league_id=cfg.league_id, year=cfg.year, espn_s2=cfg.espn_s2, swid=cfg.swid
        )
    except ESPNAccessDenied as e:
        missing = [n for n, v in (("ESPN_S2", cfg.espn_s2), ("ESPN_SWID", cfg.swid)) if not v]
        if missing:
            raise SystemExit(
                f"ESPN refused access: this league is private and {' and '.join(missing)} "
                "is not set. Add it as a repository secret with exactly that name."
            ) from e
        raise SystemExit(
            "ESPN refused the cookies: they may be expired or copied incompletely. "
            "Copy espn_s2 and SWID again (SWID includes its {curly braces})."
        ) from e
    my_team = next((t for t in league.teams if t.team_id == cfg.team_id), None)
    if my_team is None:
        ids = ", ".join(f"{t.team_id}={t.team_name}" for t in league.teams)
        raise SystemExit(f"team_id {cfg.team_id} not found. Teams in this league: {ids}")

    # Read rosters and free agents for the day being planned: a move made
    # tonight is on ESPN's roster for tomorrow, not today.
    today = datetime.now(EASTERN).date().isoformat()
    plan_day = as_of or today
    period = planning_period(league.scoringPeriodId, period_dates(league), plan_day)
    rosters = {t.team_id: t.roster for t in league.teams}
    if period != league.scoringPeriodId:
        try:
            rosters = {**rosters, **rosters_for_period(league, period)}
            print(f"Rosters as of ESPN scoring period {period} ({plan_day}); "
                  f"current is {league.scoringPeriodId}")
        except Exception as e:  # noqa: BLE001 - fall back to today's rosters
            print(f"Couldn't read rosters for period {period} ({type(e).__name__}: {e})")
            period = league.scoringPeriodId
    rostered = [
        normalize_player(p, cfg.year, fantasy_team=t.team_name)
        for t in league.teams
        for p in rosters.get(t.team_id, t.roster)
    ]
    free_agents = [
        normalize_player(p, cfg.year)
        for p in league.free_agents(week=period, size=cfg.free_agent_pool)
    ]
    counts = _slot_counts(league)
    data = {
        "today": plan_day,
        "scoring_period": period,
        "league_name": league.settings.name,
        "my_team": {"id": my_team.team_id, "name": my_team.team_name},
        "scoring": _scoring(league),
        "acquisition_limit": league.settings.matchup_acquisition_limit,
        "ir_slots": _ir_slots(counts),
        "starting_slots": _starting_slots(counts),
        "matchup": fetch_matchup(league, cfg.team_id),
        "schedule": _schedule(league),
        "rostered": rostered,
        "free_agents": free_agents,
    }
    return league, data

