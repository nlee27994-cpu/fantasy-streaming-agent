"""Breakout tracker: every NBA player (rostered or not, every rookie),
using the variant that won backtest/breakouts.py: next-60-days fantasy points
per game = (his earlier minutes + the share of his recent minutes change that
players like him kept) x his steadied FP/min. "Players like him" = gain or
loss, injury-fueled or not, rookie/second-year or veteran, learned from
2022-23 .. 2025-26.

Declining players use the variant that won backtest/declines.py: the same
retention-weighted minutes x FP/min pulled part of the way (fit, ~20%) back
toward his prior FP/min, because a hot shooting rate is the best warning
sign of a fall.
"""

import pandas as pd

from backtest import breakouts, declines


def _owner(data: dict) -> dict:
    out = {str(p["id"]): p["fantasy_team"] for p in data["rostered"]}
    for p in data["free_agents"]:
        out.setdefault(str(p["id"]), "FA")
    return out


def track(data: dict, raw_current: pd.DataFrame, current: pd.DataFrame,
          live_feats: pd.DataFrame, today, season: int) -> list[dict]:
    hist_g = breakouts.games()                    # finished seasons (data/ folder)
    last = breakouts.season_lines(hist_g)
    learn = breakouts.history_snapshots(hist_g, last, [2023, 2024, 2025, 2026])
    falls = declines.RetentionReverted().fit(learn)
    model = falls.ret

    first = hist_g.groupby("athlete_id").season.min()
    g = breakouts.assemble(raw_current, current, live_feats, first)
    g = g[g.game_date <= pd.Timestamp(today)]
    snap = breakouts.snapshot(g, pd.Timestamp(today) + pd.Timedelta(days=1), season, last)
    if snap.empty:
        return []
    snap["proj"] = model(snap).to_numpy()
    snap["proj_dn"] = falls(snap).to_numpy()
    owners, mine = _owner(data), data["my_team"]["name"]
    out = []
    for _, r in snap.iterrows():
        if pd.isna(r.proj):
            continue
        key = tuple(k[0] for k in breakouts._groups(r.to_frame().T))
        notes = []
        if r.traded:
            notes.append(f"traded: {int(r.r_gp)} games with new team, old role ignored")
        elif pd.notna(r.e_mpg) and abs(r.d_min) >= 2:
            notes.append(f"min {r.e_mpg:.0f} -> {r.r_mpg:.0f}")
        if abs(r.d_fpm) >= 0.05:
            notes.append(f"FP/min {r.fpm_steady:.2f} ({r.d_fpm:+.2f})")
        if pd.notna(r.d_ts) and abs(r.d_ts) >= 0.03:
            notes.append(f"TS% {100 * r.d_ts:+.0f}")
        if pd.notna(r.d_start) and abs(r.d_start) >= 0.3:
            notes.append("now starting" if r.d_start > 0 else "moved to bench")
        if r.inj_share >= 20 and pd.notna(r.d_min) and r.d_min >= 2:
            healthy = (f", {r.r_healthy_mpg:.0f} min with team healthy"
                       if pd.notna(r.r_healthy_mpg) else "")
            notes.append(f"injury-fueled ({r.inj_share:.0f} rotation min out{healthy})")
        if pd.notna(r.return_mpg) and pd.notna(r.d_min) and r.d_min >= 2:
            notes.append(f"{r.return_mpg:.0f} min after a teammate returned")
        if pd.notna(r.d_min) and abs(r.d_min) >= 2 and not r.traded:
            notes.append(f"similar players kept {model.share.get(key, 0.7):.0%} of the change")
        prior = next((x for x in (r.ls_fpm, r.e_fpm) if pd.notna(x)), None)
        if prior and r.fpm_steady - prior >= 0.08:
            notes.append(f"FP/min running hot vs {prior:.2f} before")
        if r.rookie_flag:
            notes.append("rookie")
        elif r.second:
            notes.append("2nd year")
        owner = owners.get(str(int(r.athlete_id)), "FA")
        out.append({
            "id": int(r.athlete_id), "name": r["name"],
            "owner": "you" if owner == mine else owner,
            "rookie": bool(r.rookie_flag),
            "last_season": None if pd.isna(r.ls_fpg) else round(r.ls_fpg, 1),
            "season": round(r.s_fpg, 1), "recent": round(r.r_fpg, 1),
            "projected": round(r.proj, 1),
            "vs_last": None if pd.isna(r.baseline) else round(r.proj - r.baseline, 1),
            "vs_season": round(r.proj - r.s_fpg, 1),
            "projected_down": None if pd.isna(r.proj_dn) else round(r.proj_dn, 1),
            "down_vs_last": None if pd.isna(r.baseline) or pd.isna(r.proj_dn)
            else round(r.proj_dn - r.baseline, 1),
            "down_vs_season": None if pd.isna(r.proj_dn) else round(r.proj_dn - r.s_fpg, 1),
            "notes": notes,
        })
    return out
