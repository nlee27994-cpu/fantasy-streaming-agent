"""Trade finder: packages other teams could offer for one of your players.

Value of a player = projected fantasy points per game over the rest of the
season above replacement (what the best free agents give you for nothing),
from the breakout tracker's backtested 60-day projection when it has him,
else the rest-of-season rule. Players listed OUT count 25% less.

A team's gain from a trade = value in - value out - value of anyone it has
to drop to make roster room (a team receiving fewer players than it sends
fills the spot with a free agent, worth 0 above replacement). A package is
shown when you gain and the other team stays close to even, so a manager
could plausibly say yes.
"""

from itertools import combinations

OUT_DISCOUNT = 0.75
THEIR_FLOOR = -2.0      # the other side may lose up to 2 FP/G above replacement
MAX_IN = 3


def player_values(evals: list[dict], tracker: list[dict] | None, fas: list[dict]) -> tuple[dict, float]:
    proj = {r["id"]: r["projected"] for r in tracker or []}
    fa_vals = sorted((proj.get(f["id"], f["ros_value"]) for f in fas), reverse=True)
    repl = fa_vals[2] if len(fa_vals) >= 3 else (fa_vals[0] if fa_vals else 0.0)
    out = {}
    for e in evals:
        v = proj.get(e["id"], e["ros_value"])
        if e["injury_status"] in ("OUT", "INJURY_RESERVE"):
            v *= OUT_DISCOUNT
        out[e["id"]] = {"name": e["name"], "team": e["fantasy_team"], "pro": e["pro_team"],
                        "pos": e["positions"], "status": e["injury_status"],
                        "fpg": round(v, 1), "vorp": max(0.0, v - repl)}
    return out, repl


def _gain(vals, team_ids, give, get):
    """VORP change for a team that sends `give` and receives `get`."""
    keep = [i for i in team_ids if i not in give]
    extra = len(get) - len(give)
    dropped = sorted(vals[i]["vorp"] for i in keep)[:extra] if extra > 0 else []
    return sum(vals[i]["vorp"] for i in get) - sum(vals[i]["vorp"] for i in give) - sum(dropped)


def packages(vals: dict, me: str, star_id: int, top: int = 12) -> list[dict]:
    teams = {}
    for i, v in vals.items():
        teams.setdefault(v["team"], []).append(i)
    mine = teams[me]
    # my add-ons: lower players I could include to balance a 2-for-2 / 2-for-3
    sweeteners = [i for i in sorted(mine, key=lambda i: vals[i]["vorp"]) if i != star_id][:6]
    deals = []
    for team, ids in teams.items():
        if team == me:
            continue
        pool = [i for i in sorted(ids, key=lambda i: -vals[i]["vorp"]) if vals[i]["vorp"] > 0][:9]
        for n_in in range(1, MAX_IN + 1):
            for get in combinations(pool, n_in):
                for give in [(star_id,)] + [(star_id, s) for s in sweeteners]:
                    if len(give) > n_in + 1:
                        continue
                    mg, tg = _gain(vals, mine, give, get), _gain(vals, ids, get, give)
                    if mg > 0 and tg >= THEIR_FLOOR:
                        deals.append({"team": team, "give": give, "get": get,
                                      "my_gain": mg, "their_gain": tg})
    # best for you first, at most 3 per team, no near-duplicates of the same core
    deals.sort(key=lambda d: (-(d["my_gain"] + min(0.0, d["their_gain"])), len(d["get"])))
    out, per_team, cores = [], {}, set()
    for d in deals:
        core = (d["team"], d["get"][0])
        if per_team.get(d["team"], 0) >= 3 or core in cores:
            continue
        per_team[d["team"]] = per_team.get(d["team"], 0) + 1
        cores.add(core)
        out.append(d)
        if len(out) >= top:
            break
    return out


def render(vals: dict, repl: float, star_id: int, deals: list[dict]) -> list[str]:
    star = vals[star_id]

    def names(ids):
        return " + ".join(f"{vals[i]['name']} ({vals[i]['fpg']}"
                          f"{', ' + vals[i]['status'] if vals[i]['status'] != 'ACTIVE' else ''})"
                          for i in ids)

    lines = ["", f"## Trade ideas for {star['name']}",
             f"_Projected FP/G rest of season; replacement level (3rd-best free agent) = "
             f"{repl:.1f}. {star['name']}: {star['fpg']}. Gain = FP/G above replacement per "
             f"game, after dropping or adding players for roster room._", "",
             "| Team | You send | You get | Your gain | Their gain |", "|---|---|---|---|---|"]
    if not deals:
        lines.append("| - | - | No package helps you and stays fair to them | | |")
    for d in deals:
        lines.append(f"| {d['team']} | {names(d['give'])} | {names(d['get'])} "
                     f"| {d['my_gain']:+.1f} | {d['their_gain']:+.1f} |")
    return lines
