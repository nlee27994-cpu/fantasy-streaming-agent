from datetime import date

import pytest

from espn_api.basketball.player import Player

from fantasy_agent.analyze import analyze, games_between, week_window
from fantasy_agent.config import (DEFAULT_BLEND, DEFAULT_CLAUDE, DEFAULT_OPPORTUNITY,
                                  Config)
from fantasy_agent.fetch import normalize_player
from fantasy_agent.render import render

YEAR = 2027
CATS = ["PTS", "REB", "AST", "STL", "BLK", "3PM", "FG%", "FT%", "TO"]


def cfg(**kw):
    c = Config(league_id=1, year=YEAR, team_id=1, **kw)
    c.blend, c.claude = DEFAULT_BLEND, DEFAULT_CLAUDE
    # these tests check the mechanics, so pin the share their numbers were worked out with
    c.opportunity = {**DEFAULT_OPPORTUNITY, "share_of_vacated": 0.30}
    return c


def line(mpg, pts, reb=4, ast=2, stl=0.8, blk=0.4, tpm=1.2, fgm=5, fga=11, ftm=2, fta=2.5, to=1.5):
    return {"MIN": mpg, "PTS": pts, "REB": reb, "AST": ast, "STL": stl, "BLK": blk, "3PM": tpm,
            "FGM": fgm, "FGA": fga, "FTM": ftm, "FTA": fta, "TO": to}


def player(pid, name, team, pos, season, last7=None, status="ACTIVE", fantasy_team=None,
           slot="BE", gp=20):
    stats = {"total": {"avg": season, "gp": gp, "fpts": 0}}
    stats["last_7"] = {"avg": last7 or season, "gp": 3, "fpts": 0}
    stats["last_15"] = {"avg": last7 or season, "gp": 6, "fpts": 0}
    stats["last_30"] = {"avg": season, "gp": 12, "fpts": 0}
    return {"id": pid, "name": name, "pro_team": team, "positions": pos, "injury_status": status,
            "fantasy_team": fantasy_team, "lineup_slot": slot, "stats": stats}


def snapshot():
    me = "My Team"
    rostered = [
        # a deep enough population for z-scores
        *[player(100 + i, f"Rostered {i}", "BOS", ["SF"], line(30, 15 + i, reb=5 + i % 3),
                 fantasy_team="Other") for i in range(12)],
        # my roster
        player(1, "Star", "DEN", ["PG"], line(35, 27, ast=8), fantasy_team=me, slot="PG"),
        player(2, "Bench Scrub", "UTA", ["SG"], line(18, 6, reb=2, ast=1, tpm=0.5),
               fantasy_team=me),
        player(3, "Injured Guy", "UTA", ["PF"], line(28, 14), status="OUT", fantasy_team=me),
        # an injured starter on LAL, rostered elsewhere
        player(50, "LAL Starter", "LAL", ["PG", "SG"], line(34, 24), status="OUT",
               fantasy_team="Other"),
    ]
    free_agents = [
        # backup behind the injured starter; minutes not yet up
        player(200, "LAL Backup", "LAL", ["PG"], line(20, 9, ast=4)),
        # minutes already spiking
        player(201, "Hot Hand", "MIA", ["SF"], line(18, 7), last7=line(32, 16, reb=6)),
        # good but his own team plays once this week
        player(202, "One Game Guy", "PHO", ["C"], line(28, 13, reb=9, blk=1.5)),
        player(203, "Hurt FA", "MIA", ["C"], line(25, 12), status="OUT"),
    ]
    week = ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20"]
    schedule = {"LAL": week[:4], "MIA": week[:3], "PHO": week[:1], "UTA": week[:3],
                "DEN": week[:3], "BOS": week[:3]}
    return {"today": "2026-12-16", "league_name": "Test", "my_team": {"id": 1, "name": me},
            "scoring": {"type": "categories", "categories": CATS, "reverse": ["TO"], "points": {}},
            "schedule": schedule, "rostered": rostered, "free_agents": free_agents}


def test_normalize_real_espn_player_shape():
    """Feed ESPN's raw JSON through espn_api's own Player class."""
    raw = {
        "id": 42, "fullName": "Test Player", "defaultPositionId": 1, "lineupSlotId": 12,
        "eligibleSlots": [0, 5, 11, 12], "proTeamId": 13, "injuryStatus": "DAY_TO_DAY",
        "playerPoolEntry": {"player": {
            "injuryStatus": "DAY_TO_DAY", "injured": False,
            "stats": [
                {"id": "002027", "seasonId": YEAR, "scoringPeriodId": 0, "appliedTotal": 300,
                 "appliedAverage": 30.0, "stats": {"0": 200, "40": 300, "42": 10},
                 "averageStats": {"0": 20.0, "40": 30.0, "42": 1.0}},
                {"id": "012027", "seasonId": YEAR, "scoringPeriodId": 0, "appliedTotal": 90,
                 "appliedAverage": 30.0, "stats": {"0": 75, "40": 105, "42": 3},
                 "averageStats": {"0": 25.0, "40": 35.0, "42": 1.0}},
            ]}},
    }
    n = normalize_player(Player(raw, YEAR), YEAR, fantasy_team="X")
    assert n["pro_team"] == "LAL"
    assert n["positions"] == ["PG"]
    assert n["injury_status"] == "DAY_TO_DAY"
    assert n["stats"]["total"]["avg"]["PTS"] == 20.0
    assert n["stats"]["total"]["avg"]["MIN"] == 30.0
    assert n["stats"]["total"]["gp"] == 10
    assert n["stats"]["last_7"]["avg"]["MIN"] == 35.0


def test_week_window_and_games():
    start, end = week_window(date(2026, 12, 16), "sunday", True)  # a Wednesday
    assert (start, end) == (date(2026, 12, 16), date(2026, 12, 20))
    assert games_between({"LAL": ["2026-12-15", "2026-12-16", "2026-12-21"]}, "LAL", start, end) == 1


def test_injury_opportunity_and_minutes_spike():
    r = analyze(snapshot(), cfg())
    fas = {p["name"]: p for p in r["top_free_agents"]}

    backup = fas["LAL Backup"]["minutes"]
    assert [a["name"] for a in backup["absent_teammates"]] == ["LAL Starter"]
    assert backup["projected_bump"] == 10  # capped: 0.3 * 34 MPG = 10.2

    hot = fas["Hot Hand"]["minutes"]
    assert hot["trend"] == 14 and hot["projected_bump"] == 0
    assert any("minutes up" in x for x in fas["Hot Hand"]["reasons"])

    assert "Hurt FA" not in fas                      # injured free agents are skipped
    assert fas["One Game Guy"]["games_left"] == 1


def test_moves_drops_and_ir():
    r = analyze(snapshot(), cfg(protected=[], max_moves=2))
    drops = [d["name"] for d in r["drop_candidates"]]
    assert "Star" not in drops[:2]
    assert r["suggested_moves"], "a streamer should beat the bench scrub"
    assert r["suggested_moves"][0]["drop"] in {"Bench Scrub", "Injured Guy"}
    assert r["consider_ir"] == ["Injured Guy"]

    protected = analyze(snapshot(), cfg(protected=["Bench Scrub", "Injured Guy"]))
    assert all(m["drop"] not in {"Bench Scrub", "Injured Guy"} for m in protected["suggested_moves"])


def test_points_league():
    data = snapshot()
    data["scoring"] = {"type": "points", "categories": [], "reverse": [],
                       "points": {"PTS": 1, "REB": 1, "AST": 2, "STL": 4, "BLK": 4, "TO": -2,
                                  "FGMI": -1, "FTMI": -1, "3PM": 1}}
    r = analyze(data, cfg())
    assert r["scoring"] == "points"
    assert r["top_free_agents"][0]["per_game_value"] > 0


def test_missing_makes_do_not_crash():
    data = snapshot()
    odd = player(300, "Odd Stats", "LAL", ["SG"], line(22, 10))
    for w in odd["stats"].values():
        w["avg"].pop("FTM", None)
    data["free_agents"].append(odd)
    r = analyze(data, cfg())
    assert "Odd Stats" in {p["name"] for p in r["top_free_agents"]}


def test_long_term_absence_is_not_counted_twice():
    data = snapshot()
    starter = next(p for p in data["rostered"] if p["name"] == "LAL Starter")
    del starter["stats"]["last_7"]          # hasn't played in over a week
    r = analyze(data, cfg())
    backup = next(p for p in r["top_free_agents"] if p["name"] == "LAL Backup")
    assert backup["minutes"]["projected_bump"] == 0
    assert any("already in his stats" in x for x in backup["reasons"])


def test_player_losing_minutes_gets_no_injury_boost():
    data = snapshot()
    data["free_agents"].append(
        player(301, "Benched Big", "LAL", ["PG"], line(18, 8), last7=line(5, 2)))
    r = analyze(data, cfg())
    benched = next(p for p in r["top_free_agents"] if p["name"] == "Benched Big")
    assert benched["minutes"]["projected_bump"] == 0


def test_returning_teammate_takes_minutes_back():
    data = snapshot()
    # Hot Hand's minutes jumped (32 last 7 vs 18 season) while a MIA starter sat.
    # The starter is healthy again but played 0 of MIA's last 3 games.
    data["schedule"]["MIA"] = ["2026-12-11", "2026-12-13", "2026-12-15"] + data["schedule"]["MIA"]
    back = player(60, "MIA Starter", "MIA", ["SF"], line(33, 20), fantasy_team="Other")
    del back["stats"]["last_7"]
    data["rostered"].append(back)

    before = next(p for p in analyze(snapshot(), cfg())["top_free_agents"] if p["name"] == "Hot Hand")
    after = next(p for p in analyze(data, cfg())["top_free_agents"] if p["name"] == "Hot Hand")
    assert [t["name"] for t in after["minutes"]["returning_teammates"]] == ["MIA Starter"]
    assert after["minutes"]["projected_give_back"] == 9.9   # 0.3 * 33, under his +14 jump
    assert after["per_game_value"] < before["per_game_value"]
    if after["breakout"]:
        assert "MIA Starter" in after["breakout"]["may_depend_on"]
    assert any("back from injury" in x for x in after["reasons"])


def test_drops_weakest_long_term_player_not_worst_this_week():
    data = snapshot()
    me = "My Team"
    # Hot streaker: strong last 7 days, weak season. Solid starter: steady.
    data["rostered"] = [p for p in data["rostered"] if p["fantasy_team"] != me]
    data["rostered"] += [
        player(70, "Hot Streaker", "BOS", ["SG"], line(19, 7), last7=line(32, 22, reb=6, ast=4), fantasy_team=me),
        player(71, "Solid Starter", "DEN", ["PG"], line(32, 13), fantasy_team=me),
    ]
    streaker = data["rostered"][-2]
    streaker["stats"]["last_15"] = streaker["stats"]["total"]  # only the last week is hot
    data["free_agents"] = [player(72, "Great Streamer", "LAL", ["PG"], line(30, 22))]
    r = analyze(data, cfg(max_moves=1))
    weeks = {d["name"]: d["week_value"] for d in r["drop_candidates"]}
    assert weeks["Hot Streaker"] > weeks["Solid Starter"]  # the old rule would drop Solid
    assert r["suggested_moves"][0]["drop"] == "Hot Streaker"


def test_breakout_flagged_and_streamer_not():
    data = snapshot()
    riser = player(400, "Late Riser", "DEN", ["SG"], line(16, 7))
    riser["stats"]["last_15"] = {"avg": line(30, 17, reb=5, ast=4), "gp": 7, "fpts": 0}
    riser["stats"]["last_30"] = {"avg": line(28, 15, reb=5, ast=3), "gp": 13, "fpts": 0}
    data["free_agents"].append(riser)
    r = analyze(data, cfg())
    names = [p["name"] for p in r["breakout_candidates"]]
    assert "Late Riser" in names
    assert "One Game Guy" not in names           # steady player, no jump
    late = next(p for p in r["breakout_candidates"] if p["name"] == "Late Riser")
    assert late["breakout"]["mpg_30"] == 28 and late["breakout"]["may_depend_on"] == []


def test_protected_names_ignore_suffixes():
    r = analyze(snapshot(), cfg(protected=["bench scrub jr."]))
    assert "Bench Scrub" not in [d["name"] for d in r["drop_candidates"]]
    assert any(p["protected"] for p in r["my_roster"] if p["name"] == "Bench Scrub")


def test_full_ir_is_detected():
    data = snapshot()
    data["rostered"].append(player(80, "Cade", "DET", ["PG"], line(35, 26), status="OUT",
                                   fantasy_team="My Team", slot="IR"))
    data["ir_slots"] = 1
    r = analyze(data, cfg())
    assert r["ir"]["used_by"] == ["Cade"] and r["ir"]["free"] == 0
    assert r["consider_ir"] == []                       # no slot to move Injured Guy into
    assert r["ir"]["hurt_outside_ir"] == ["Injured Guy"]

    data["ir_slots"] = 2
    assert analyze(data, cfg())["consider_ir"] == ["Injured Guy"]


def test_one_guard_back_one_newly_out_roughly_cancel():
    """Recent jump came while two guards sat; one returns, another goes out."""
    data = snapshot()
    data["schedule"]["MIA"] = ["2026-12-11", "2026-12-13", "2026-12-15"] + data["schedule"]["MIA"]
    back = player(60, "Guard Back", "MIA", ["SF"], line(30, 18), fantasy_team="Other")
    del back["stats"]["last_7"]
    newly_out = player(61, "Guard Out", "MIA", ["SF"], line(30, 18), status="OUT",
                       fantasy_team="Other")
    data["rostered"] += [back, newly_out]
    hot = next(p for p in analyze(data, cfg())["top_free_agents"] if p["name"] == "Hot Hand")
    m = hot["minutes"]
    # +14 jump: 9 is the returning guard (gives back); the other 5 is already showing.
    # New absences project +10 (capped), so +5 is still to come. Old formula: 0.
    assert m["projected_give_back"] == 9.0 and m["projected_bump"] == 5.0
    assert hot["plays_today"] is True


def test_projection_inputs():
    pd = pytest.importorskip("pandas")
    from fantasy_agent.projection import DEFAULT_POINTS, default_points, upcoming_rows

    assert default_points({"type": "points", "points": {**DEFAULT_POINTS, "OREB": 0}})
    assert not default_points({"type": "points", "points": {**DEFAULT_POINTS, "TO": -1}})
    assert not default_points({"type": "categories", "points": {}})

    box = pd.DataFrame([
        # Ann played for Utah; ESPN now lists her with the Lakers (a trade)
        {"season": 2027, "game_id": g, "game_date": pd.Timestamp(f"2026-12-0{g}"),
         "team_id": t, "team_abbreviation": a, "athlete_id": pid,
         "athlete_display_name": n, "pos": "G"}
        for g in (1, 2) for pid, n, t, a in
        [(1, "Ann", 26, "UTAH"), (2, "Bea", 26, "UTAH"), (3, "Cy", 13, "LAL")]])
    data = {"rostered": [], "free_agents": [
        {"id": 1, "pro_team": "LAL", "injury_status": "ACTIVE"},
        {"id": 2, "pro_team": "UTA", "injury_status": "OUT"}],
        "schedule": {"UTA": ["2026-12-03"], "LAL": ["2026-12-02", "2026-12-04"]}}
    rows = upcoming_rows(box, data, date(2026, 12, 2)).set_index("athlete_id")
    assert rows.loc[1, "team_id"] == 13 and str(rows.loc[1, "game_date"].date()) == "2026-12-04"
    assert not rows.loc[2, "available"]          # ESPN says out -> absent
    assert rows.loc[3, "available"] and rows.upcoming.all()
    assert (rows.game_id < 0).all()


def test_projection_overrides_per_game_value():
    data = snapshot()
    pid = str(analyze(snapshot(), cfg())["top_free_agents"][-1]["id"])
    data["projections"] = {pid: 99.0}
    r = analyze(data, cfg())
    fa = next(p for p in r["top_free_agents"] if str(p["id"]) == pid)
    assert fa["per_game_value"] == 99.0 and fa["source"] == "model"
    assert "minutes x FP/min" in r["model_note"]
    data["projections"] = {pid: {"pts": 30.0, "min": 25.0, "fpm": 1.2}}
    fa = next(p for p in analyze(data, cfg())["top_free_agents"] if str(p["id"]) == pid)
    assert (fa["per_game_value"], fa["proj_min"], fa["proj_fpm"]) == (30.0, 25.0, 1.2)


def test_espn_summary_parses_like_the_season_file():
    import json
    from pathlib import Path

    from fantasy_agent.espn_box import parse_summary

    d = json.loads((Path(__file__).parent / "fixtures/espn_summary_401910117.json").read_text())
    rows = {r["athlete_display_name"]: r for r in parse_summary(d)}
    assert len(rows) == 29
    r = next(iter(rows.values()))
    assert r["game_id"] == 401910117 and r["season"] == 2027 and r["season_type"] == 2
    assert str(r["game_date"]) == "2026-12-16"      # 00:00Z = 7 PM Eastern the day before
    assert {r["team_abbreviation"] for r in rows.values()} == {"BOS", "WSH"}
    played = [r for r in rows.values() if not r["did_not_play"]]
    assert all(r["minutes"] >= 0 and r["field_goals_attempted"] >= r["field_goals_made"]
               for r in played)


def test_fill_from_espn_appends_missing_games(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    from fantasy_agent import espn_box, projection

    path = tmp_path / "player_box_2027.parquet"
    pd.DataFrame([{"game_id": 1, "game_date": "2026-12-15", "athlete_id": 9}]).to_parquet(path)
    seen = {}

    def fake(after, through, known):
        seen.update(after=after, through=through, known=known)
        return [{"game_id": 2, "game_date": date(2026, 12, 17), "athlete_id": 9}]

    monkeypatch.setattr(espn_box, "recent_rows", fake)
    assert projection.fill_from_espn(path, date(2026, 12, 18)) == 1
    assert seen == {"after": date(2026, 12, 14), "through": date(2026, 12, 18), "known": {1}}
    assert sorted(pd.read_parquet(path).game_id) == [1, 2]


def test_prediction_log_and_scorecard(tmp_path):
    pd = pytest.importorskip("pandas")
    from fantasy_agent import tracking

    log, card = tmp_path / "p.csv", tmp_path / "card.md"
    feats = pd.DataFrame({"game_date": ["2026-12-18"] * 3, "athlete_id": [1, 2, 3],
                          "athlete_display_name": ["A", "B", "C"], "team_id": [5, 5, 5],
                          "pred_min": [30.0, 20.0, 10.0], "pred_fpm": [1.0, 1.0, 1.0],
                          "pred_pts": [30.0, 20.0, 10.0], "min_l7": [20.0, 20.0, 20.0],
                          "fpts_l7": [20.0, 20.0, 20.0]})
    tracking.log_predictions(feats, "2026-12-17", "m", log)
    tracking.log_predictions(feats.assign(pred_min=[32.0, 20.0, 10.0]), "2026-12-18", "m", log)
    assert len(pd.read_csv(log)) == 3                       # last prediction per game kept
    box = pd.DataFrame({"game_date": ["2026-12-18"] * 2, "athlete_id": [1, 2],
                        "minutes": [32.0, 20.0], "fpts": [32.0, 20.0]})  # C was scratched
    line = tracking.scorecard(box, "2026-12-18", log, card)
    assert "2 player-games" in line and "minutes off by 0.0" in line
    assert "naive 6.0" in line                               # |20-32| and |20-20| -> 6
    assert "Model scorecard" in card.read_text()


def test_planning_period_uses_the_roster_for_the_planned_day():
    from fantasy_agent.fetch import planning_period

    dates = {60: "2026-12-16", 61: "2026-12-17", 62: "2026-12-18", 64: "2026-12-20"}
    assert planning_period(61, dates, "2026-12-18") == 62   # tonight's adds count tomorrow
    assert planning_period(61, dates, "2026-12-19") == 64   # no games that day: next one
    assert planning_period(62, dates, "2026-12-17") == 62   # never behind ESPN's current
    assert planning_period(61, dates, "2027-05-01") == 61   # past the schedule


def test_matchup_projection_counts_only_starters_on_game_days():
    from fantasy_agent.analyze import project_matchup

    def p(i, pts, team="AAA", status="ACTIVE", slot="BE"):
        return {"id": i, "name": f"P{i}", "pro_team": team, "injury_status": status,
                "lineup_slot": slot, "per_game_value": pts}
    sched = {"AAA": ["2026-12-18", "2026-12-19"], "BBB": ["2026-12-19"]}
    team = [p(1, 40), p(2, 30), p(3, 20), p(4, 50, status="OUT"), p(5, 60, slot="IR"),
            p(6, 25, team="BBB", status="DAY_TO_DAY")]
    r = project_matchup(team, sched, date(2026, 12, 18), date(2026, 12, 19), slots=2)
    # 12/18: best 2 of 40/30/20 = 70; 12/19: DTD player misses his next game -> 70
    assert r["points"] == 140.0 and r["days"][0]["benched"] == ["P3"]


def test_matchup_section_in_report():
    data = snapshot()
    other = next(p["fantasy_team"] for p in data["rostered"]
                 if p["fantasy_team"] != data["my_team"]["name"])
    data["matchup"] = {"opponent": other, "my_score": 500.0, "opp_score": 450.0,
                       "espn_my_projected": -1, "espn_opp_projected": -1}
    data["starting_slots"] = 10
    data["scoring"] = {"type": "points", "categories": [], "reverse": [],
                       "points": {"PTS": 1, "REB": 1, "AST": 2, "STL": 4, "BLK": 4, "TO": -2}}
    m = analyze(data, cfg())["matchup"]
    assert m["my_final"] >= 500 and 0 <= m["win_prob"] <= 1
    assert "This week vs" in render(analyze(data, cfg()), None)


def test_breakout_tracker_section():
    from fantasy_agent.render import _tracker

    rows = [{"id": i, "name": f"P{i}", "owner": "FA" if i % 2 else "you", "rookie": i == 3,
             "last_season": None if i == 3 else 15.0, "season": 20.0, "recent": 25.0,
             "projected": 20.0 + i, "vs_last": 5.0 + i, "vs_season": float(i),
             "notes": ["min 20 -> 26"]} for i in range(1, 6)]
    text = "\n".join(_tracker(rows))
    assert "Breakouts vs last season" in text and "Rookies" in text and "P3" in text
    assert "Free agents rising: P5" in text


def test_declining_section():
    from fantasy_agent.render import _tracker

    rows = [{"id": i, "name": f"P{i}", "owner": "you" if i == 1 else "FA", "rookie": False,
             "last_season": 30.0, "season": 25.0, "recent": 24.0, "projected": 24.0,
             "vs_last": -6.0, "vs_season": -1.0, "projected_down": 25.0 - i,
             "down_vs_last": -5.0 - i, "down_vs_season": -float(i), "notes": []}
            for i in range(1, 5)]
    rows.append({**rows[0], "id": 9, "name": "Gone", "season": 10.0, "down_vs_last": -25.0})
    text = "\n".join(_tracker(rows))
    assert "Declining players" in text and "Falling from here" in text
    decl = text[text.index("Down vs last season"):text.index("Falling from here")]
    assert decl.index("P4") < decl.index("P1") and "Gone" not in decl  # already collapsed
    assert "Your players" not in text or "P1" in text


def test_site_builds_pages(tmp_path):
    from fantasy_agent.site import build

    rep = tmp_path / "r"
    rep.mkdir()
    for d in ("2026-12-19", "2026-12-20"):
        (rep / f"{d}.md").write_text(
            f"# Team <b>x</b>: daily streaming report, {d}\n_meta_\n\n## Suggested moves\n- Add **A**\n\n"
            "## Declining players\n| Player | Change |\n|---|---|\n| P | -3.0 |\n")
    out = build(rep, tmp_path / "site")
    page = out.read_text()
    assert "2026-12-20" in page and 'id="declining-players"' in page
    assert "<b>x</b>" not in page and 'class="neg"' in page and "<table>" in page
    assert (tmp_path / "site" / "days" / "2026-12-19.html").exists()
    assert "2026-12-19" in (tmp_path / "site" / "archive.html").read_text()
    assert build(tmp_path / "none", tmp_path / "empty") is None
    assert (tmp_path / "empty" / "index.html").exists()


def test_trade_packages_help_me_and_stay_fair():
    from fantasy_agent import trade

    def e(i, team, ros, status="ACTIVE"):
        return {"id": i, "name": f"P{i}", "fantasy_team": team, "pro_team": "X",
                "positions": ["C"], "injury_status": status, "ros_value": ros}

    me = [e(1, "me", 55.0)] + [e(10 + k, "me", 27.0 - k) for k in range(5)]
    them = [e(20, "A", 40.0), e(21, "A", 38.0), e(22, "A", 30.0), e(23, "A", 26.0),
            e(24, "A", 25.0)]
    fas = [e(90 + k, None, 26.0 - k) for k in range(4)]
    vals, repl = trade.player_values(me + them, None, fas)
    assert repl == 24.0
    deals = trade.packages(vals, "me", 1)
    assert deals and all(d["my_gain"] > 0 and d["their_gain"] >= trade.THEIR_FLOOR for d in deals)
    assert all(1 in d["give"] for d in deals)
    text = "\n".join(trade.render(vals, repl, 1, deals))
    assert "Trade ideas for P1" in text and "P20" in text
