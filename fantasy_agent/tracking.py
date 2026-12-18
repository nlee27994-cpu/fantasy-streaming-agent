"""The model's own report card, kept in the repo so it builds up over time.

Every run appends what it predicted for each player's next game (minutes,
fantasy points per minute, points) to history/predictions.csv. Once those
games are in the box scores, they are scored against what happened, next to
a naive "last 7 games" guess, in history/scorecard.md. The model also
retrains every run on this season's games so far, so this is where you can
see whether that learning is paying off.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HISTORY = Path("history")
LOG = HISTORY / "predictions.csv"
CARD = HISTORY / "scorecard.md"
COLS = ["run_date", "game_date", "athlete_id", "name", "team_id", "pred_min", "pred_fpm",
        "pred_pts", "naive_min", "naive_pts", "model"]


def log_predictions(feats: pd.DataFrame, run_date: str, model: str, path: Path = LOG) -> None:
    """feats: the upcoming-game rows with pred_min / pred_fpm / pred_pts."""
    new = pd.DataFrame({
        "run_date": run_date,
        "game_date": pd.to_datetime(feats.game_date).dt.date.astype(str),
        "athlete_id": feats.athlete_id.astype(int),
        "name": feats.athlete_display_name,
        "team_id": feats.team_id.astype(int),
        "pred_min": feats.pred_min.round(1), "pred_fpm": feats.pred_fpm.round(3),
        "pred_pts": feats.pred_pts.round(1),
        "naive_min": feats.min_l7.round(1), "naive_pts": feats.fpts_l7.round(1),
        "model": model,
    })[COLS]
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLS)
    both = pd.concat([old, new], ignore_index=True)
    # several runs before one game: keep the last prediction made before it
    both = both.drop_duplicates(["game_date", "athlete_id"], keep="last")
    both.to_csv(path, index=False)


def _match(log: pd.DataFrame, box: pd.DataFrame) -> pd.DataFrame:
    """Join predictions to what happened. A player absent from the box
    score (a late scratch) has no result and is left out."""
    box = box.assign(game_date=pd.to_datetime(box.game_date).dt.date.astype(str))
    actual = box.groupby(["game_date", "athlete_id"]).agg(
        minutes=("minutes", "sum"), fpts=("fpts", "sum")).reset_index()
    return log.merge(actual, on=["game_date", "athlete_id"], how="inner")


def _metrics(m: pd.DataFrame) -> dict:
    played = m.minutes >= 6
    fpm = m.fpts / m.minutes.clip(lower=1)
    naive_fpm = m.naive_pts / m.naive_min.clip(lower=1)
    w = m.minutes[played]
    wavg = lambda e: float(np.average(e[played], weights=w)) if played.any() else float("nan")
    return {
        "games": len(m),
        "min_mae": float((m.pred_min - m.minutes).abs().mean()),
        "min_mae_naive": float((m.naive_min - m.minutes).abs().mean()),
        "min_bias": float((m.pred_min - m.minutes).mean()),
        "fpm_mae": wavg((m.pred_fpm - fpm).abs()),
        "fpm_mae_naive": wavg((naive_fpm - fpm).abs()),
        "pts_mae": float((m.pred_pts - m.fpts).abs().mean()),
        "pts_mae_naive": float((m.naive_pts - m.fpts).abs().mean()),
    }


def scorecard(box: pd.DataFrame, today: str, path: Path = LOG, card: Path = CARD) -> str | None:
    """Score every logged prediction whose game is now in the box scores.
    Writes the scorecard file and returns a one-line summary for the report."""
    if not path.exists():
        return None
    m = _match(pd.read_csv(path), box)
    if m.empty:
        return None
    end = pd.Timestamp(today)
    windows = {"Last 7 days": 7, "Last 30 days": 30, "Season": 10_000}
    rows = {}
    for label, days in windows.items():
        part = m[pd.to_datetime(m.game_date) > end - pd.Timedelta(days=days)]
        if len(part):
            rows[label] = _metrics(part)
    lines = [
        "# Model scorecard", "",
        f"Predictions made before each game vs. what happened (updated {today}). "
        "Lower is better; 'naive' is the player's last-7-games average.", "",
        "| Window | Games | Minutes MAE (naive) | Minutes bias | FP/min MAE (naive) "
        "| Points MAE (naive) |",
        "|---|---|---|---|---|---|",
    ]
    for label, r in rows.items():
        lines.append(f"| {label} | {r['games']} | {r['min_mae']:.2f} ({r['min_mae_naive']:.2f}) "
                     f"| {r['min_bias']:+.2f} | {r['fpm_mae']:.3f} ({r['fpm_mae_naive']:.3f}) "
                     f"| {r['pts_mae']:.2f} ({r['pts_mae_naive']:.2f}) |")
    # by week, so improvement over the season is visible
    m["week"] = pd.to_datetime(m.game_date).dt.to_period("W-SUN").astype(str)
    lines += ["", "## By week", "", "| Week | Games | Minutes MAE (naive) | Points MAE (naive) |",
              "|---|---|---|---|"]
    for wk, part in m.groupby("week"):
        r = _metrics(part)
        lines.append(f"| {wk} | {r['games']} | {r['min_mae']:.2f} ({r['min_mae_naive']:.2f}) "
                     f"| {r['pts_mae']:.2f} ({r['pts_mae_naive']:.2f}) |")
    card.parent.mkdir(parents=True, exist_ok=True)
    card.write_text("\n".join(lines) + "\n")
    label, r = next(iter(rows.items()))
    return (f"model check, {label.lower()} ({r['games']} player-games): minutes off by "
            f"{r['min_mae']:.1f} (naive {r['min_mae_naive']:.1f}), points off by "
            f"{r['pts_mae']:.1f} (naive {r['pts_mae_naive']:.1f})")
