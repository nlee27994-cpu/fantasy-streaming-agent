"""The competing predictors of a player's fantasy points in one game.

A and B need no training. C and D are fit on the training seasons only.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

FEATURES = ["min_l3", "min_l7", "min_l15", "min_szn", "fpts_l3", "fpts_l7", "fpts_l15",
            "fpts_szn", "fpm_szn", "fpm_l15", "team_ref_min", "vac_fresh", "vac_fresh_pos",
            "vac_long", "ret_min", "ret_min_pos", "n_absent", "depth_rank",
            "self_returning", "pos_C", "pos_G", "pos_F"]
CONTEXT = ["opp_defense", "rest_days", "home"]


def _x(df, cols=FEATURES):
    return df[cols].astype(float).fillna(df[cols].astype(float).median())


def model_a_recent_average(df: pd.DataFrame) -> np.ndarray:
    """A: his last 7 games' average. Ignores who is out."""
    return df["fpts_l7"].to_numpy()


def model_b_agent_rule(df: pd.DataFrame, share: float = 0.30, cap: float = 10.0) -> np.ndarray:
    """B: the live agent's current rule, translated from day windows to games
    (last 7 days ~ 3 games, last 15 days ~ 7 games)."""
    blend_f = 0.45 * df.fpts_l3 + 0.30 * df.fpts_l7 + 0.25 * df.fpts_szn
    blend_m = 0.45 * df.min_l3 + 0.30 * df.min_l7 + 0.25 * df.min_szn
    expected = np.minimum(cap, share * df.vac_fresh_pos)
    expected = np.where(df.min_l3 < df.min_szn - 4, 0.0, expected)
    already = np.maximum(0.0, df.min_l3 - df.min_szn)
    give_back = np.minimum(already, share * df.ret_min_pos)
    bump = np.maximum(0.0, expected - (already - give_back))
    factor = np.clip((blend_m + bump - give_back) / blend_m.clip(lower=1), 0.5, 1.5)
    return (blend_f * factor).to_numpy()


class FittedShare:
    """C: the agent rule's shape, with the share of vacated minutes and the
    stat-window weights fit from data (least squares on minutes)."""

    def fit(self, df):
        # minutes change vs his recent level, explained by vacated / returning minutes
        base = 0.5 * df.min_l3 + 0.3 * df.min_l7 + 0.2 * df.min_szn
        y = df.minutes - base
        X = df[["vac_fresh_pos", "vac_long", "ret_min_pos"]].to_numpy()
        self.share = Ridge(alpha=1.0).fit(X, y)
        return self

    def predict(self, df):
        base_m = 0.5 * df.min_l3 + 0.3 * df.min_l7 + 0.2 * df.min_szn
        delta = self.share.predict(df[["vac_fresh_pos", "vac_long", "ret_min_pos"]].to_numpy())
        minutes = np.clip(base_m + delta, 0, 44)
        fpm = 0.6 * df.fpm_l15 + 0.4 * df.fpm_szn
        return (minutes * fpm).to_numpy()


class LinearModel:
    """D: a ridge regression on every feature."""

    def fit(self, df):
        self.m = Ridge(alpha=10.0).fit(_x(df), df.fpts)
        return self

    def predict(self, df):
        return self.m.predict(_x(df))


class BoostedTrees:
    """E: gradient-boosted trees on every feature; can learn interactions such
    as 'deep bench guard + starting guard out'."""

    def fit(self, df):
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                               max_leaf_nodes=31, min_samples_leaf=50,
                                               random_state=0).fit(_x(df), df.fpts)
        return self

    def predict(self, df):
        return self.m.predict(_x(df))


class BoostedTreesContext(BoostedTrees):
    """F: boosted trees plus game context: opponent defense, rest, home/away."""

    cols = FEATURES + CONTEXT

    def fit(self, df):
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                               max_leaf_nodes=31, min_samples_leaf=50,
                                               random_state=0).fit(_x(df, self.cols), df.fpts)
        return self

    def predict(self, df):
        return self.m.predict(_x(df, self.cols))


class TwoStage:
    """G: trees predict minutes; points = minutes x his points per minute,
    scaled by the opponent's defense."""

    cols = FEATURES + CONTEXT

    def fit(self, df):
        self.m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                               max_leaf_nodes=31, min_samples_leaf=50,
                                               random_state=0).fit(_x(df, self.cols), df.minutes)
        return self

    def predict(self, df):
        minutes = np.clip(self.m.predict(_x(df, self.cols)), 0, 48)
        fpm = 0.6 * df.fpm_l15 + 0.4 * df.fpm_szn
        return (minutes * fpm * df.opp_defense.fillna(1.0)).to_numpy()


class Ensemble:
    """H: the average of the linear model and trees with context."""

    def fit(self, df):
        self.parts = [LinearModel().fit(df), BoostedTreesContext().fit(df)]
        return self

    def predict(self, df):
        return np.mean([p.predict(df) for p in self.parts], axis=0)
