"""Formats the analysis as Markdown."""


def _fmt(v):
    return f"{v:+.2f}" if isinstance(v, float) else str(v)


def _table(players: list[dict], show_team: bool = True) -> str:
    head = "| Player | Team | Pos | Status | Today | Games | Per game | Week | ROS | MPG L7 / Szn | Proj min × FP/min |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|---|\n"
    rows = []
    for p in players:
        m = p["minutes"]
        status = "" if p["injury_status"] == "ACTIVE" else p["injury_status"]
        proj = (f"{p['proj_min']:.1f} × {p['proj_fpm']:.2f}"
                if p.get("proj_min") is not None and p.get("proj_fpm") is not None else "")
        rows.append(
            f"| {p['name']} | {p['pro_team']} | {'/'.join(p['positions'])} | {status} "
            f"| {'✓' if p.get('plays_today') else ''} | {p['games_left']} | {_fmt(p['per_game_value'])} | {_fmt(p['week_value'])} "
            f"| {_fmt(p['ros_value'])} | {m['last7_mpg']} / {m['season_mpg']} | {proj} |"
        )
    return head + "\n".join(rows)


def _tracker(rows: list[dict]) -> list[str]:
    """Breakout tracker: all players, three lists."""
    def table(title, players, key, proj="projected"):
        lines = ["", f"### {title}",
                 "| Player | Owner | Last szn | Season | Last 10 | Next 60 days | Change | Why |",
                 "|---|---|---|---|---|---|---|---|"]
        for p in players:
            last = (p["last_season"] if p["last_season"] is not None
                    else "rookie" if p["rookie"] else "-")
            lines.append(f"| {p['name']} | {p['owner']} | {last} | {p['season']} | {p['recent']} "
                         f"| **{p[proj]}** | {p[key]:+.1f} | {'; '.join(p['notes'])} |")
        return lines

    relevant = [p for p in rows if p["projected"] >= 18]
    out = ["", "## Breakout tracker (every player; projected FP/G for the next 60 days)"]
    out += table("Breakouts vs last season (rookies: vs their first games)",
                 sorted([p for p in relevant if p["vs_last"] is not None],
                        key=lambda p: p["vs_last"], reverse=True)[:12], "vs_last")
    out += table("Still rising: should beat his season average from here",
                 sorted(relevant, key=lambda p: p["vs_season"], reverse=True)[:10], "vs_season")
    out += table("Rookies, best projected",
                 sorted([p for p in rows if p["rookie"]], key=lambda p: p["projected"],
                        reverse=True)[:8], "vs_season")
    fa = [p for p in relevant if p["owner"] == "FA" and p["vs_season"] >= 2]
    if fa:
        out.append("\nFree agents rising: " + ", ".join(
            f"{p['name']} ({p['projected']}, {p['vs_season']:+.1f})"
            for p in sorted(fa, key=lambda p: p["vs_season"], reverse=True)[:6]))

    # declining: players who matter (20+ FP/G), biggest projected drop first
    out += ["", "## Declining players (every player at 20+ FP/G; projected FP/G for the next 60 days)"]
    down = [p for p in rows if p.get("projected_down") is not None]
    out += table("Down vs last season (still 18+ FP/G now)",
                 sorted([p for p in down if p["down_vs_last"] is not None
                         and p["last_season"] is not None and p["last_season"] >= 20
                         and p["season"] >= 18],
                        key=lambda p: p["down_vs_last"])[:12], "down_vs_last", "projected_down")
    out += table("Falling from here: should come in under his season average",
                 sorted([p for p in down if p["season"] >= 20],
                        key=lambda p: p["down_vs_season"])[:10], "down_vs_season",
                 "projected_down")
    mine = [p for p in down if p["owner"] == "you" and p["season"] >= 15
            and p["down_vs_season"] <= -2]
    if mine:
        out.append("\nYour players trending down: " + ", ".join(
            f"{p['name']} ({p['projected_down']}, {p['down_vs_season']:+.1f})"
            for p in sorted(mine, key=lambda p: p["down_vs_season"])))
    return out


def render(report: dict, advice: str | None) -> str:
    out = [
        f"# {report['my_team']}: daily streaming report, {report['today']}",
        f"_{report.get('league_name') or ''} · {report['scoring']} league · "
        f"week {report['week']['start']} to {report['week']['end']}_",
        f"_{report.get('model_note', '')}_",
        "",
    ]
    if advice:
        out += ["## Advice", advice, ""]
    mu = report.get("matchup")
    if mu:
        lead = mu["my_final"] - mu["opp_final"]
        out += [f"## This week vs {mu['opponent']}",
                f"- Now: **{mu['my_score']:.1f}** to **{mu['opp_score']:.1f}**",
                f"- Projected final (through {mu['through']}): **{mu['my_final']:.1f}** to "
                f"**{mu['opp_final']:.1f}** ({lead:+.1f}); chance you win: "
                f"**{100 * mu['win_prob']:.0f}%**",
                f"- Still to come: you +{mu['my_remaining']['points']:.1f}, them "
                f"+{mu['opp_remaining']['points']:.1f} (best {mu['slots']} with a game each day count)",
                "", "| Day | Your games (counted) | Your pts | Their games (counted) | Their pts |",
                "|---|---|---|---|---|"]
        for a, b in zip(mu["my_remaining"]["days"], mu["opp_remaining"]["days"]):
            out.append(f"| {a['date']} | {a['games']} ({a['counted']}) | {a['points']:.1f} "
                       f"| {b['games']} ({b['counted']}) | {b['points']:.1f} |")
        for side, label in (("my_remaining", "Your players"), ("opp_remaining", "Their players")):
            out += ["", f"| {label} | Team | Status | Per game | Games | Counted | Points |",
                    "|---|---|---|---|---|---|---|"]
            for r in mu[side].get("players", []):
                status = "" if r["status"] == "ACTIVE" else r["status"]
                out.append(f"| {r['name']} | {r['pro_team']} | {status} | {r['per_game']:.1f} "
                           f"| {r['games']} | {r['counted']} | **{r['points']:.1f}** |")
            out.append(f"| **Total** | | | | | | **{mu[side]['points']:.1f}** |")
        benched = sorted({n for d in mu["my_remaining"]["days"] for n in d["benched"]})
        if benched:
            out.append(f"\nYour players left out on a full day: {', '.join(benched)}")
        if mu.get("espn_my_projected", -1) not in (-1, None):
            out.append(f"\n_ESPN's own projection: {mu['espn_my_projected']:.1f} to "
                       f"{mu['espn_opp_projected']:.1f}_")
        out.append("")

    tr = report.get("trade")
    if tr:
        from fantasy_agent.trade import render as trade_render
        out += trade_render(tr["vals"], tr["repl"], tr["star"], tr["deals"]) + [""]

    out.append("## Suggested moves")
    if report["suggested_moves"]:
        out += [f"- Add **{m['add']}**, drop **{m['drop']}** (+{m['week_gain']} this week, "
                f"{m['ros_change']:+} per game rest of season)"
                for m in report["suggested_moves"]]
    else:
        out.append("- No free agent beats your weakest players this week.")
    ir = report["ir"]
    if report["consider_ir"]:
        out.append(f"- Move to IR: {', '.join(report['consider_ir'])}")
    blocked = [n for n in ir["hurt_outside_ir"] if n not in report["consider_ir"]]
    if blocked:
        full = f"IR is full ({', '.join(ir['used_by'])})" if ir["used_by"] else "No IR slot"
        out.append(f"- {full}, so {', '.join(blocked)} takes a roster spot while out")
    out.append("")

    out += ["## Top free agents for this week", _table(report["top_free_agents"][:10]), ""]
    out.append("Why they rank:")
    for p in report["top_free_agents"][:5]:
        out.append(f"- **{p['name']}**: " + "; ".join(p["reasons"]))
    bt = report.get("breakout_tracker")
    if bt:
        out += _tracker(bt)
    elif report.get("breakout_candidates"):
        out += ["", "## Breakout watch (sustained over the last 2-4 weeks)",
                "| Player | Team | Pos | MPG 30 days / Szn | Value recent / Szn | Note |",
                "|---|---|---|---|---|---|"]
        for p in report["breakout_candidates"]:
            b = p["breakout"]
            note = ("may shrink with these healthy: " + ", ".join(b["may_depend_on"])
                    if b["may_depend_on"] else "no long-term injury behind it")
            out.append(f"| {p['name']} | {p['pro_team']} | {'/'.join(p['positions'])} "
                       f"| {b['mpg_30']} / {b['mpg_season']} "
                       f"| {_fmt(b['recent_value'])} / {_fmt(b['season_value'])} | {note} |")
    out += ["", "## Your drop candidates (weakest rest of season)",
            _table(report["drop_candidates"]), ""]
    out += ["## Your roster", _table(report["my_roster"]), ""]
    for p in report["my_roster"]:
        notes = [x for x in p["reasons"] if "left this week" not in x]
        if notes:
            out.append(f"- **{p['name']}**: " + "; ".join(notes))
    out.append("")
    return "\n".join(out)
