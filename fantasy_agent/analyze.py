"""The scoring model. Pure functions over the plain dicts from fetch.py.

How a free agent is valued for streaming:
  1. Blend recent stat windows into one per-game line (recent games count more).
  2. If rotation players ahead of him on his NBA team are out, project extra
     minutes, minus whatever increase his recent minutes already show. If
     teammates just came back from injury, take back the recent jump in his
     minutes that their absence explains. Scale his counting stats to match.
  3. Turn that line into one number: fantasy points per game in a points
     league, or the sum of category z-scores in a categories league.
  4. Multiply by the games his NBA team has left in your matchup week.

When the backtested minutes x rate model (fantasy_agent/projection.py) has a projection
for a player, it replaces steps 1-3 for the per-game number; the minutes
notes above are still shown as the explanation.

Your weakest players by rest-of-season value are the drop candidates, and a
move is suggested when a free agent beats one of them for this week.
"""

import re
from datetime import date, timedelta
from statistics import mean, pstdev

OUT_STATUSES = {"OUT", "INJURY_RESERVE", "SUSPENSION"}
SHAKY_STATUSES = {"DAY_TO_DAY", "QUESTIONABLE", "DOUBTFUL", "GAME_TIME_DECISION"}
PCT_PARTS = {"FG%": ("FGM", "FGA"), "FT%": ("FTM", "FTA"), "3PT%": ("3PM", "3PA")}
RATE_KEYS = {"FG%", "FT%", "3PT%", "AFG%", "A/TO", "PPM", "FTR", "STR", "GP", "GS"}
MIN_GP = {"last_7": 2, "last_15": 3, "last_30": 4, "total": 3, "projected": 0}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


# --- stat lines ------------------------------------------------------------

def minutes(line: dict | None) -> float:
    if not line:
        return 0.0
    return line.get("MIN") or line.get("MPG") or 0.0


def _with_derived(avg: dict) -> dict:
    line = dict(avg)
    for made, att, miss in (("FGM", "FGA", "FGMI"), ("FTM", "FTA", "FTMI"), ("3PM", "3PA", "3PMI")):
        if miss not in line and made in line and att in line:
            line[miss] = line[att] - line[made]
    return line


def blend(player: dict, weights: dict) -> dict | None:
    """Weighted per-game line across stat windows that have enough games."""
    parts = []
    for window, w in weights.items():
        s = player["stats"].get(window)
        if s and s["gp"] >= MIN_GP.get(window, 1) and w > 0:
            parts.append((w, _with_derived(s["avg"])))
    if not parts:  # early season or barely played: fall back to ESPN's projection
        s = player["stats"].get("projected") or player["stats"].get("total")
        if not s:
            return None
        parts = [(1.0, _with_derived(s["avg"]))]
    total_w = sum(w for w, _ in parts)
    keys = set().union(*(line.keys() for _, line in parts))
    line = {k: sum(w * l.get(k, 0.0) for w, l in parts) / total_w for k in keys}
    for pct, (made, att) in PCT_PARTS.items():  # recompute % from blended volume
        if line.get(att) and made in line:
            line[pct] = line[made] / line[att]
    return line


def scale(line: dict, factor: float) -> dict:
    """Scale counting stats (not percentages or ratios) by a minutes factor."""
    return {k: (v if k in RATE_KEYS else v * factor) for k, v in line.items()}


# --- value models ----------------------------------------------------------

class PointsModel:
    def __init__(self, weights: dict):
        self.weights = weights

    def value(self, line: dict) -> float:
        return sum(w * line.get(stat, 0.0) for stat, w in self.weights.items())

    def breakdown(self, line: dict) -> dict:
        return {}


class CategoryModel:
    """Sum of z-scores against the population of rostered players. Percentage
    categories use volume-weighted impact: (pct - league pct) * attempts."""

    def __init__(self, categories, reverse, punt, population: list[dict]):
        self.cats = [c for c in categories if c not in set(punt)]
        self.reverse = set(reverse)
        self.league_pct, self.mu, self.sigma = {}, {}, {}
        for cat in self.cats:
            if cat in PCT_PARTS:
                made, att = PCT_PARTS[cat]
                tot_att = sum(l.get(att, 0) for l in population)
                self.league_pct[cat] = (
                    sum(l.get(made, 0) for l in population) / tot_att if tot_att else 0
                )
            raw = [self._raw(cat, l) for l in population]
            self.mu[cat] = mean(raw) if raw else 0.0
            self.sigma[cat] = (pstdev(raw) if len(raw) > 1 else 0.0) or 1.0

    def _raw(self, cat, line):
        if cat in PCT_PARTS:
            made, att = PCT_PARTS[cat]
            a = line.get(att, 0.0)
            pct = line.get(made, 0.0) / a if a else self.league_pct.get(cat, 0)
            return (pct - self.league_pct.get(cat, 0)) * a
        return line.get(cat, 0.0)

    def breakdown(self, line: dict) -> dict:
        out = {}
        for cat in self.cats:
            z = (self._raw(cat, line) - self.mu[cat]) / self.sigma[cat]
            out[cat] = round(-z if cat in self.reverse else z, 2)
        return out

    def value(self, line: dict) -> float:
        return sum(self.breakdown(line).values())


def build_model(scoring: dict, punt: list, population: list[dict]):
    if scoring["type"] == "points":
        return PointsModel(scoring["points"])
    cats = scoring["categories"] or ["PTS", "REB", "AST", "STL", "BLK", "3PM", "FG%", "FT%", "TO"]
    reverse = scoring["reverse"] or (["TO"] if "TO" in cats else [])
    return CategoryModel(cats, reverse, punt, population)


# --- schedule --------------------------------------------------------------

def week_window(today: date, week_ends_on: str, count_today: bool) -> tuple[date, date]:
    end_idx = WEEKDAYS.index(week_ends_on.lower())
    end = today + timedelta(days=(end_idx - today.weekday()) % 7)
    start = today if count_today else today + timedelta(days=1)
    return start, end


def games_between(schedule: dict, team: str, start: date, end: date) -> int:
    return sum(1 for d in schedule.get(team, []) if start <= date.fromisoformat(d) <= end)


# --- injuries and minutes --------------------------------------------------

def team_absences(players: list[dict], min_mpg: float) -> dict:
    """NBA team -> rotation players who are out (weight 1) or shaky (weight 0.5).

    "fresh" means he played in the last 7 days, so his absence is new. A player
    out longer than that is already missing from his teammates' recent stats,
    and counting his minutes again would double-count the opportunity."""
    out: dict = {}
    for p in players:
        status = p["injury_status"]
        if status not in OUT_STATUSES and status not in SHAKY_STATUSES:
            continue
        season_mpg = minutes((p["stats"].get("total") or {}).get("avg"))
        if season_mpg < min_mpg:
            continue
        out.setdefault(p["pro_team"], []).append({
            "id": p["id"],
            "name": p["name"],
            "positions": p["positions"],
            "status": status,
            "mpg": round(season_mpg, 1),
            "weight": 1.0 if status in OUT_STATUSES else 0.5,
            "fresh": (p["stats"].get("last_7") or {}).get("gp", 0) >= 1,
        })
    return out


def team_returns(players: list[dict], schedule: dict, today: date, min_mpg: float) -> dict:
    """NBA team -> rotation players who are healthy now but missed 2+ of their
    team's games in the last 7 days: they are back and will take minutes back."""
    week_ago, yesterday = today - timedelta(days=7), today - timedelta(days=1)
    out: dict = {}
    for p in players:
        if p["injury_status"] != "ACTIVE":
            continue
        season_mpg = minutes((p["stats"].get("total") or {}).get("avg"))
        if season_mpg < min_mpg:
            continue
        team_games = games_between(schedule, p["pro_team"], week_ago, yesterday)
        played = (p["stats"].get("last_7") or {}).get("gp", 0)
        if team_games - played >= 2:
            out.setdefault(p["pro_team"], []).append({
                "id": p["id"], "name": p["name"], "positions": p["positions"],
                "mpg": round(season_mpg, 1), "missed": int(team_games - played),
            })
    return out


def minutes_outlook(player: dict, absences: dict, returns: dict, opp: dict) -> dict:
    season = minutes((player["stats"].get("total") or {}).get("avg"))
    last7 = minutes((player["stats"].get("last_7") or {}).get("avg")) or season
    vacated, who = 0.0, []
    for a in absences.get(player["pro_team"], []):
        if a["id"] == player["id"]:
            continue
        overlap = 1.0 if set(a["positions"]) & set(player["positions"]) else 0.5
        if a["fresh"]:
            vacated += a["mpg"] * a["weight"] * overlap
        who.append(a)
    expected_bump = min(opp["max_bump"], opp["share_of_vacated"] * vacated)
    if last7 < season - 4:  # losing minutes: he's outside the rotation, not inheriting it
        expected_bump = 0.0
    already_showing = max(0.0, last7 - season)

    # Teammates back from injury reclaim minutes: take back the recent jump.
    reclaimed, back = 0.0, []
    for r in returns.get(player["pro_team"], []):
        if r["id"] == player["id"]:
            continue
        overlap = 1.0 if set(r["positions"]) & set(player["positions"]) else 0.5
        reclaimed += r["mpg"] * overlap
        back.append(r)
    give_back = min(already_showing, opp["share_of_vacated"] * reclaimed)
    # The part of his recent jump that returning teammates explain is about to
    # vanish, so it must not also count as "already showing" a new absence.
    bump = max(0.0, expected_bump - (already_showing - give_back))
    return {
        "season_mpg": round(season, 1),
        "last7_mpg": round(last7, 1),
        "trend": round(last7 - season, 1),
        "vacated_minutes": round(vacated, 1),
        "absent_teammates": who,
        "projected_bump": round(bump, 1),
        "returning_teammates": back,
        "projected_give_back": round(give_back, 1),
    }


# --- the report ------------------------------------------------------------

def _reasons(p: dict) -> list[str]:
    r = []
    m = p["minutes"]
    if m["trend"] >= 4:
        r.append(f"minutes up: {m['last7_mpg']} MPG last 7 days vs {m['season_mpg']} season")
    elif m["trend"] <= -4:
        r.append(f"minutes down: {m['last7_mpg']} MPG last 7 days vs {m['season_mpg']} season")
    def names(group):
        return ", ".join(f"{a['name']} ({a['status']}, {a['mpg']} MPG)" for a in group)
    fresh = [a for a in m["absent_teammates"] if a["fresh"]]
    old = [a for a in m["absent_teammates"] if not a["fresh"]]
    if fresh:
        r.append(f"teammates newly out: {names(fresh)}")
    if old:
        r.append(f"out over a week, already in his stats: {names(old)}")
    if m["returning_teammates"]:
        back = ", ".join(f"{t['name']} ({t['mpg']} MPG, missed {t['missed']} of last week's games)"
                         for t in m["returning_teammates"])
        r.append(f"teammates back from injury: {back}")
    if m["projected_give_back"] >= 1:
        r.append(f"expect about -{m['projected_give_back']} MPG as they take minutes back")
    if m["projected_bump"] >= 2:
        r.append(f"projected +{m['projected_bump']} MPG not yet in his recent numbers")
    g = p["games_left"]
    r.append(f"{g} game{'' if g == 1 else 's'} left this week")
    if p["injury_status"] in SHAKY_STATUSES:
        r.append(f"own status: {p['injury_status']}")
    return r


def breakout(player: dict, model, minutes_info: dict) -> dict | None:
    """Production over the last 2-4 weeks against the season. A sustained jump
    that no fresh injury explains points to a lasting role change: a hold, not
    a one-week stream."""
    st = player["stats"]
    if (st.get("last_15") or {}).get("gp", 0) < 3 or (st.get("last_30") or {}).get("gp", 0) < 4:
        return None
    recent = blend(player, {"last_15": 0.5, "last_30": 0.5})
    season = blend(player, {"total": 1.0})
    if recent is None or season is None:
        return None
    recent_v, season_v = model.value(recent), model.value(season)
    long_out = [a["name"] for a in minutes_info["absent_teammates"] if not a["fresh"]]
    long_out += [t["name"] for t in minutes_info["returning_teammates"]]  # already back
    return {
        "recent_value": round(recent_v, 2),
        "season_value": round(season_v, 2),
        "jump": round(recent_v - season_v, 2),
        "mpg_30": round(minutes((st.get("last_30") or {}).get("avg")), 1),
        "mpg_season": minutes_info["season_mpg"],
        "games_30": int(st["last_30"]["gp"]),
        "may_depend_on": long_out,  # teammates out long-term or just back: role may shrink
    }


def is_breakout(b: dict | None) -> bool:
    if not b or b["jump"] <= 0:
        return False
    return b["mpg_30"] - b["mpg_season"] >= 3 or b["jump"] >= 0.15 * abs(b["season_value"])


def norm_name(name: str) -> str:
    name = re.sub(r"[^a-z ]", "", name.lower())
    return " ".join(w for w in name.split() if w not in {"jr", "sr", "ii", "iii", "iv"})


def evaluate(player, model, cfg, absences, returns, schedule, start, end,
             projections=None) -> dict | None:
    stream_line = blend(player, cfg.blend["stream"])
    ros_line = blend(player, cfg.blend["ros"])
    if stream_line is None or ros_line is None:
        return None
    m = minutes_outlook(player, absences, returns, cfg.opportunity)
    base_mpg = minutes(stream_line)
    change = m["projected_bump"] - m["projected_give_back"]
    factor = min(1.5, max(0.5, (base_mpg + change) / base_mpg)) if base_mpg else 1.0
    per_game = model.value(scale(stream_line, factor))
    projected = (projections or {}).get(str(player["id"]))
    proj_min = proj_fpm = None
    if isinstance(projected, dict):  # minutes x points-per-minute model
        proj_min, proj_fpm = projected.get("min"), projected.get("fpm")
        projected = projected["pts"]
    if projected is not None:  # the backtested model, when it covers him
        per_game = projected
    out = player["injury_status"] in OUT_STATUSES
    games = 0 if out else games_between(schedule, player["pro_team"], start, end)
    plays_today = not out and start.isoformat() in schedule.get(player["pro_team"], [])
    if player["injury_status"] in SHAKY_STATUSES:
        games = max(0, games - 1)  # assume he misses one
    p = {
        "id": player["id"],
        "name": player["name"],
        "pro_team": player["pro_team"],
        "positions": player["positions"],
        "injury_status": player["injury_status"],
        "fantasy_team": player.get("fantasy_team"),
        "lineup_slot": player.get("lineup_slot"),
        "per_game_value": round(per_game, 2),
        "source": "model" if projected is not None else "rule",
        "proj_min": proj_min,
        "proj_fpm": proj_fpm,
        "ros_value": round(model.value(ros_line), 2),
        "games_left": games,
        "plays_today": plays_today,
        "week_value": round(per_game * games, 2) + 0.0,  # + 0.0 turns -0.0 into 0.0
        "minutes": m,
        "breakout": breakout(player, model, m),
        "category_breakdown": model.breakdown(scale(stream_line, factor)),
    }
    p["reasons"] = _reasons(p)
    return p


def project_matchup(players: list[dict], schedule: dict, start: date, end: date,
                    slots: int) -> dict:
    """Points a fantasy team should still add from `start` through `end`:
    each day, its best `slots` healthy players with a game (ESPN only counts
    starters). OUT players and anyone in an IR slot score nothing; a
    day-to-day player is assumed to miss his next game."""
    total, var, days = 0.0, 0.0, []
    skipped = set()
    per = {p["id"]: {"name": p["name"], "pro_team": p["pro_team"], "status": p["injury_status"],
                     "per_game": p["per_game_value"], "games": 0, "counted": 0, "points": 0.0}
           for p in players}
    day = start
    while day <= end:
        d = day.isoformat()
        playing = []
        for p in players:
            if p["injury_status"] in OUT_STATUSES or p.get("lineup_slot") == "IR":
                continue
            if d not in schedule.get(p["pro_team"], []):
                continue
            if p["injury_status"] in SHAKY_STATUSES and p["id"] not in skipped:
                skipped.add(p["id"])
                continue
            playing.append(p)
        best = sorted(playing, key=lambda p: p["per_game_value"], reverse=True)[:slots]
        for p in playing:
            per[p["id"]]["games"] += 1
        for p in best:
            per[p["id"]]["counted"] += 1
            per[p["id"]]["points"] += p["per_game_value"]
        pts = sum(p["per_game_value"] for p in best)
        # game-to-game spread of one player's points: ~8.3 + 0.17 x his average
        var += sum((8.3 + 0.17 * max(p["per_game_value"], 0)) ** 2 for p in best)
        days.append({"date": d, "games": len(playing), "counted": len(best),
                     "points": round(pts, 1),
                     "benched": [p["name"] for p in playing if p not in best]})
        total += pts
        day += timedelta(days=1)
    players_out = sorted(per.values(), key=lambda r: (-r["points"], -r["per_game"]))
    for r in players_out:
        r["points"] = round(r["points"], 1)
    return {"points": round(total, 1), "sd": round(var ** 0.5, 1), "days": days,
            "players": players_out}


def matchup_outlook(data: dict, mine: list[dict], theirs: list[dict], start: date,
                    end: date) -> dict | None:
    m = data.get("matchup")
    if not m or not m.get("opponent"):
        return None
    from math import erf, sqrt

    slots = data.get("starting_slots") or 10
    me = project_matchup(mine, data["schedule"], start, end, slots)
    them = project_matchup(theirs, data["schedule"], start, end, slots)
    my_final = (m["my_score"] or 0) + me["points"]
    their_final = (m["opp_score"] or 0) + them["points"]
    sd = sqrt(me["sd"] ** 2 + them["sd"] ** 2) or 1.0
    win = 0.5 * (1 + erf((my_final - their_final) / (sd * sqrt(2))))
    return {**m, "slots": slots, "my_remaining": me, "opp_remaining": them,
            "my_final": round(my_final, 1), "opp_final": round(their_final, 1),
            "win_prob": round(win, 3), "through": end.isoformat()}


def analyze(data: dict, cfg) -> dict:
    today = date.fromisoformat(data["today"])
    start, end = week_window(today, cfg.week_ends_on, cfg.count_today)
    everyone = data["rostered"] + data["free_agents"]
    absences = team_absences(everyone, cfg.opportunity["min_rotation_mpg"])
    returns = team_returns(everyone, data["schedule"], today, cfg.opportunity["min_rotation_mpg"])

    population = [
        l for l in (blend(p, {"total": 1.0}) for p in data["rostered"]) if l and minutes(l) >= 10
    ]
    model = build_model(data["scoring"], cfg.punt, population)

    def ev(p):
        try:
            return evaluate(p, model, cfg, absences, returns, data["schedule"], start, end,
                            data.get("projections"))
        except Exception as e:  # noqa: BLE001 - one odd stat line must not sink the report
            print(f"Skipped {p['name']}: {type(e).__name__}: {e}")
            return None

    mine = [p for p in data["rostered"] if p["fantasy_team"] == data["my_team"]["name"]]
    my_eval = [e for e in map(ev, mine) if e]
    matchup = None
    if (data.get("matchup") and data["matchup"].get("opponent")
            and data["scoring"]["type"] == "points"):  # a z-score sum isn't a score
        theirs = [p for p in data["rostered"] if p["fantasy_team"] == data["matchup"]["opponent"]]
        opp_eval = [e for e in map(ev, theirs) if e]
        matchup = matchup_outlook(data, my_eval, opp_eval, start, end)
    fas = [e for e in map(ev, data["free_agents"]) if e and e["injury_status"] not in OUT_STATUSES]
    fas.sort(key=lambda e: e["week_value"], reverse=True)

    protected = {norm_name(n) for n in cfg.protected}
    for e in my_eval:
        e["protected"] = norm_name(e["name"]) in protected
    droppable = [e for e in my_eval if e["lineup_slot"] != "IR" and not e["protected"]]
    droppable.sort(key=lambda e: e["ros_value"])
    drop_pool = droppable[: cfg.drop_pool_size]

    moves, used = [], set()
    for fa in fas:
        if len(moves) >= cfg.max_moves:
            break
        options = [d for d in drop_pool if d["id"] not in used]
        if not options:
            break
        # Drop the weakest rest-of-season player the add still beats this week,
        # not whoever is worst this week: a short hot streak shouldn't protect
        # a fringe player at the cost of a better long-term one.
        winners = [d for d in options if fa["week_value"] - d["week_value"] > cfg.min_week_gain]
        if not winners:
            continue
        drop = min(winners, key=lambda d: d["ros_value"])
        moves.append({
            "add": fa["name"], "drop": drop["name"],
            "week_gain": round(fa["week_value"] - drop["week_value"], 2),
            "ros_change": round(fa["ros_value"] - drop["ros_value"], 2),
        })
        used.add(drop["id"])

    trade = None
    if data.get("trade_for"):
        from fantasy_agent import trade as trades
        league = my_eval + [e for e in map(ev, data["rostered"])
                            if e and e["fantasy_team"] != data["my_team"]["name"]]
        target = norm_name(data["trade_for"])
        star = next((e for e in my_eval if norm_name(e["name"]) == target), None)
        if star is None:
            print(f"Trade ideas skipped: {data['trade_for']} is not on your roster")
        else:
            vals, repl = trades.player_values(league, data.get("breakouts"), fas)
            trade = {"vals": vals, "repl": repl, "star": star["id"],
                     "deals": trades.packages(vals, data["my_team"]["name"], star["id"])}

    in_ir = [e["name"] for e in my_eval if e["lineup_slot"] == "IR"]
    ir_slots = data.get("ir_slots")
    ir_free = None if ir_slots is None else max(0, ir_slots - len(in_ir))
    hurt_on_bench = [
        e["name"] for e in my_eval
        if e["injury_status"] in {"OUT", "INJURY_RESERVE"} and e["lineup_slot"] != "IR"
    ]
    ir_moves = hurt_on_bench if ir_free is None else hurt_on_bench[:ir_free]
    calibration = None
    if data["scoring"]["type"] == "points":
        pairs = [(model.value(blend(p, {"total": 1.0})), p["stats"]["total"]["fpts"])
                 for p in data["rostered"]
                 if p["stats"].get("total", {}).get("gp", 0) >= 3 and blend(p, {"total": 1.0})]
        if pairs:
            calibration = {"players": len(pairs),
                           "ours_avg": round(mean(a for a, _ in pairs), 2),
                           "espn_avg": round(mean(b for _, b in pairs), 2)}

    used = [e for e in my_eval + fas if e["source"] == "model"]
    model_note = (f"per-game points = projected minutes x FP/min (learns daily) for {len(used)} of "
                  f"{len(my_eval) + len(fas)} players; the rest use the rule"
                  + (f"; game logs through {data['box_through']}" if data.get("box_through")
                     else "")
                  + (f"; {data['scorecard']}" if data.get("scorecard") else "")
                  if used else "per-game points from the rule (model not used)")
    return {
        "model_note": model_note,
        "calibration": calibration,
        "today": data["today"],
        "week": {"start": start.isoformat(), "end": end.isoformat()},
        "league_name": data.get("league_name"),
        "my_team": data["my_team"]["name"],
        "scoring": data["scoring"]["type"],
        "categories": getattr(model, "cats", None),
        "acquisition_limit": data.get("acquisition_limit"),
        "suggested_moves": moves,
        "top_free_agents": fas[:12],
        "breakout_candidates": sorted(
            (e for e in fas if is_breakout(e["breakout"])),
            key=lambda e: e["breakout"]["recent_value"], reverse=True)[:8],
        "protected": cfg.protected,
        "drop_candidates": drop_pool,
        "my_roster": sorted(my_eval, key=lambda e: e["ros_value"], reverse=True),
        "matchup": matchup,
        "breakout_tracker": data.get("breakouts"),
        "trade": trade,
        "consider_ir": ir_moves,
        "ir": {"slots": ir_slots, "used_by": in_ir, "free": ir_free,
               "hurt_outside_ir": hurt_on_bench},
        "injury_report": absences,
        "back_from_injury": returns,
    }
