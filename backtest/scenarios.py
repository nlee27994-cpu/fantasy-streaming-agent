"""Score each model on the decisions the agent actually makes, season by
season, training only on earlier seasons (walk-forward):

  S1 Daily streamer pick: on each date, among players who play that day and
     are outside the top 156 by season average (roughly: unrostered in a
     12-team league), pick the one with the most predicted points over the
     next 7 days (per-game prediction x team games). Score = what he actually
     scored over those 7 days.
  S2 Injury fill-in: the first game a 25+ MPG player is out, pick the
     teammate (under 28 MPG) to add. Score = his actual points that week.

    python -m backtest.scenarios
"""

from pathlib import Path

import numpy as np
import pandas as pd

from backtest import models

DATA = Path("data")
TESTS = [2023, 2024, 2025, 2026]
ROSTERED = 156


def model_set():
    return {
        "Season average": lambda: None,
        "Last-7 average": lambda: None,
        "Agent rule (live)": lambda: None,
        "EWMA": models.EWMA,
        "Marcel (shrunk rate)": models.Marcel,
        "Usage redistribution (DFS)": models.UsageRedistribution,
        "WOWY": models.WOWY,
        "Boosted trees": models.TreesAll,
        "Neural net": models.NeuralNet,
        "Ensemble": models.Stack,
    }


def predict_all(train, test):
    out = {}
    for name, make in model_set().items():
        if name == "Season average":
            out[name] = models.season_average(test)
        elif name == "Last-7 average":
            out[name] = models.model_a_recent_average(test)
        elif name == "Agent rule (live)":
            out[name] = models.model_b_agent_rule(test, share=0.10)
        else:
            out[name] = make().fit(train).predict(test)
        print(f"    {name}", flush=True)
    return out


def streamer_days(test):
    """Candidate rows for S1: the day's players outside the top 156."""
    days = []
    latest = test.sort_values("game_date")[["athlete_id", "game_date", "fpts_szn"]]
    for d, g in test.groupby("game_date"):
        if g.week_games.min() < 1 or len(g) < 20:
            continue
        recent = latest[(latest.game_date <= d) & (latest.game_date > d - pd.Timedelta(days=14))]
        szn = recent.groupby("athlete_id").fpts_szn.last()
        top = set(szn.nlargest(ROSTERED).index)
        cand = g[~g.athlete_id.isin(top) & (g.apps >= 8)]
        if len(cand) >= 10:
            days.append(cand.index.to_numpy())
    return days


def injury_events(test):
    """Candidate rows for S2: first game a 25+ MPG teammate is newly out."""
    t = test.sort_values("game_date")
    team = t.groupby(["season", "team_id", "game_id", "game_date"]).vac_fresh.max().reset_index()
    team = team.sort_values("game_date")
    team["prev"] = team.groupby(["season", "team_id"]).vac_fresh.shift(1).fillna(0)
    ev = team[(team.vac_fresh - team.prev >= 25)]
    groups = []
    for _, e in ev.iterrows():
        c = t[(t.team_id == e.team_id) & (t.game_id == e.game_id) & (t.min_l7 < 28)]
        if len(c) >= 3:
            groups.append(c.index.to_numpy())
    return groups


def evaluate(groups, test, preds):
    actual = test.week_fpts.to_numpy()
    games = test.week_games.to_numpy()
    res = {}
    for name, p in preds.items():
        week_pred = np.nan_to_num(p, nan=-1e9) * games
        picked, best, top3 = [], [], []
        for idx in groups:
            order = idx[np.argsort(-week_pred[idx])]
            picked.append(actual[order[0]])
            top3.append(actual[order[:3]].mean())
            best.append(actual[idx].max())
        res[name] = {"pick": np.array(picked), "top3": np.array(top3), "best": np.array(best)}
    return res


def summarize(res, baseline="Season average", n_boot=2000):
    rng = np.random.default_rng(0)
    base = res[baseline]["pick"]
    rows = []
    for name, r in res.items():
        diff = r["pick"] - base
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
        rows.append({
            "model": name, "n": len(diff),
            "pick wk pts": round(r["pick"].mean(), 1),
            "top-3 wk pts": round(r["top3"].mean(), 1),
            "regret": round((r["best"] - r["pick"]).mean(), 1),
            f"vs {baseline}": f"{diff.mean():+.1f} [{np.percentile(boots, 2.5):+.1f}, "
                              f"{np.percentile(boots, 97.5):+.1f}]",
            "beats base %": round(100 * (diff > 0).mean() / max((diff != 0).mean(), 1e-9), 0),
        })
    return pd.DataFrame(rows).sort_values("pick wk pts", ascending=False)


def main():
    df = pd.read_parquet(DATA / "features.parquet")
    df = df.dropna(subset=["fpts_l3", "fpts_l7", "fpts_szn", "min_l3", "min_szn", "week_fpts"])
    all_s1, all_s2 = {}, {}
    for season in TESTS:
        train = df[df.season < season]
        test = df[df.season == season].reset_index(drop=True)
        print(f"Season {season}: train {len(train):,} rows, test {len(test):,}", flush=True)
        preds = predict_all(train, test)
        for store, groups in ((all_s1, streamer_days(test)), (all_s2, injury_events(test))):
            for name, r in evaluate(groups, test, preds).items():
                for k, v in r.items():
                    store.setdefault(name, {}).setdefault(k, []).append(v)
        # per-season S1 snapshot
        print(summarize(evaluate(streamer_days(test), test, preds))[["model", "n", "pick wk pts"]]
              .to_string(index=False), flush=True)
    cat = lambda s: {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in s.items()}
    pd.set_option("display.width", 200)
    for title, store in (("S1 daily streamer pick", all_s1), ("S2 injury fill-in pick", all_s2)):
        for base in ("Season average", "Agent rule (live)"):
            print(f"\n=== {title}, 2022-23 .. 2025-26 walk-forward, vs {base} ===")
            print(summarize(cat(store), baseline=base).to_string(index=False))


if __name__ == "__main__":
    main()
