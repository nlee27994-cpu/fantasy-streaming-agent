"""Leakage check for the backtest. Needs the downloaded seasons in data/
(python -m backtest.run fetches them); skipped otherwise."""

from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
features = pytest.importorskip("backtest.features")

DATA = Path("data")


@pytest.mark.skipif(not (DATA / "player_box_2025.parquet").exists(), reason="no backtest data")
def test_features_never_see_the_game_they_predict():
    raw = features.load(DATA)
    team = raw[raw.season == 2025].team_id.iloc[0]
    one = raw[(raw.season == 2025) & (raw.team_id == team)]
    game = one.sort_values("game_date").game_id.unique()[30]
    changed = one.copy()
    changed.loc[changed.game_id == game, ["minutes", "fpts", "usg"]] = 99.0
    a, b = features.build(one), features.build(changed)
    # the game's own result and the week-ahead outcome may change; no input may
    outcomes = ("minutes", "fpts", "week_fpts")
    cols = [c for c in a.columns if c not in outcomes]
    pd.testing.assert_frame_equal(a[a.game_id == game][cols].reset_index(drop=True),
                                  b[b.game_id == game][cols].reset_index(drop=True))
