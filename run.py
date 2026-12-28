"""Daily run: fetch from ESPN, score, ask Claude, deliver.

    python run.py                       # the full daily run
    python run.py --no-claude           # numbers only, no API call
    python run.py --save-snapshot s.json  # also keep the raw ESPN data
    python run.py --snapshot s.json     # re-run on saved data, no ESPN call
    python run.py --as-of 2026-12-18    # plan for another day (stats stay current)
    python run.py --trade "Nikola Jokic"  # also list trade packages for him
"""

import argparse
import json
from pathlib import Path

from fantasy_agent.analyze import analyze
from fantasy_agent.config import load_config
from fantasy_agent.notify import save, send_discord
from fantasy_agent.render import render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--snapshot", help="use saved league data instead of calling ESPN")
    ap.add_argument("--save-snapshot", help="write the fetched league data to this file")
    ap.add_argument("--no-claude", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--as-of", help="plan for this date (YYYY-MM-DD), e.g. tomorrow")
    ap.add_argument("--trade", help="also list trade packages for this player of yours")
    ap.add_argument("--healthy", help="what-if: treat these players (comma-separated) as healthy")
    args = ap.parse_args()

    cfg = load_config(args.config)
    league = None
    if args.snapshot:
        data = json.loads(Path(args.snapshot).read_text())
    else:
        from fantasy_agent.fetch import fetch_league_data
        league, data = fetch_league_data(cfg, args.as_of)
        if args.save_snapshot:
            Path(args.save_snapshot).write_text(json.dumps(data))

    if args.as_of:
        data["today"] = args.as_of
    if args.trade:
        data["trade_for"] = args.trade
    what_if = []
    if args.healthy:
        from fantasy_agent.analyze import norm_name
        wanted = {norm_name(n) for n in args.healthy.split(",") if n.strip()}
        for p in data["rostered"] + data["free_agents"]:
            if norm_name(p["name"]) in wanted:
                p["injury_status"] = "ACTIVE"
                what_if.append(p["name"])
        print(f"What-if, treated as healthy: {', '.join(what_if) or 'nobody matched'}")
    if cfg.projections and "projections" not in data:
        try:
            from fantasy_agent.projection import project
            data["projections"] = project(data, cfg)
            print(f"Model projections for {len(data['projections'])} players")
        except Exception as e:  # noqa: BLE001 - fall back to the rule, never skip the report
            print(f"Model unavailable ({type(e).__name__}: {e}); using the rule")
    report = analyze(data, cfg)
    if report["calibration"]:
        c = report["calibration"]
        print(f"Points check over {c['players']} rostered players: our fantasy points per game "
              f"{c['ours_avg']} vs ESPN's {c['espn_avg']}")

    advice = None
    if cfg.claude["enabled"] and not args.no_claude:
        news = data.get("news", {})
        if league is not None:
            from fantasy_agent.fetch import fetch_news
            ids = [p["id"] for p in report["top_free_agents"][:8] + report["drop_candidates"]]
            ids += [a["id"] for team in report["injury_report"].values() for a in team
                    if a["mpg"] >= 25][:10]  # injured starters: is a return near?
            news = fetch_news(league, ids)
        from fantasy_agent.advisor import write_advice
        advice = write_advice(report, news, cfg.claude)

    markdown = render(report, advice)
    if what_if:  # never overwrite the real report with a hypothetical one
        markdown = f"_What-if: {', '.join(what_if)} treated as healthy_\n\n" + markdown
    path = save(markdown, report["today"] + ("-what-if" if what_if else ""))
    print(markdown)
    print(f"\nSaved to {path}")
    if cfg.discord_webhook and not args.no_notify:
        send_discord(markdown, cfg.discord_webhook)


if __name__ == "__main__":
    main()
