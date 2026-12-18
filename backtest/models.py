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


# ---------------------------------------------------------------------------
# Round 2: the "intelligent" models. Each predicts points per game; the
# scenarios multiply by games in the window.

ALL = FEATURES + CONTEXT + [
    "fpts_ewm2", "fpts_ewm4", "fpts_ewm8", "fpts_ewm16", "min_ewm2", "min_ewm4", "min_ewm8",
    "min_ewm16", "usg_l15", "usg_per_min", "fpts_sd", "min_total", "redist_min", "redist_usg",
    "ret_redist_min", "wowy_fresh", "wowy_n"]


def season_average(df):
    """Baseline: his season-to-date average."""
    return df["fpts_szn"].to_numpy()


def _mae(pred, y):
    return float(np.nanmean(np.abs(pred - y)))


class EWMA:
    """Exponentially weighted average of his own games; the half-life (in
    games) is chosen on the training seasons."""

    def fit(self, df):
        self.h = min((2, 4, 8, 16), key=lambda h: _mae(df[f"fpts_ewm{h}"], df.fpts))
        return self

    def predict(self, df):
        return df[f"fpts_ewm{self.h}"].to_numpy()


class Marcel:
    """Tom Tango's Marcel idea, for one game: minutes from a recency-weighted
    blend, points per minute shrunk toward his position's average by K
    'phantom' minutes (K chosen on training seasons)."""

    def _parts(self, df, k):
        minutes = 0.5 * df.min_ewm4 + 0.3 * df.min_l15 + 0.2 * df.min_szn
        own = df.fpts_szn * df.apps
        tot = df.min_total.fillna(df.min_szn * df.apps)
        prior = df.pos.map(self.pos_rate).fillna(np.mean(list(self.pos_rate.values())))
        rate_szn = (own + k * prior) / (tot + k)
        rate = 0.5 * rate_szn + 0.5 * (df.fpts_ewm4 / df.min_ewm4.clip(lower=1))
        return minutes, rate

    def fit(self, df):
        g = df.groupby("pos")
        self.pos_rate = (g.fpts.sum() / g.minutes.sum().clip(lower=1)).to_dict()
        self.k = min((0, 50, 150, 400, 1000),
                     key=lambda k: _mae(np.prod(self._parts(df, k), axis=0), df.fpts))
        return self

    def predict(self, df):
        m, r = self._parts(df, self.k)
        return (m * r).to_numpy()


class UsageRedistribution(Marcel):
    """DFS-projection style: start from Marcel, then hand each newly-absent
    teammate's minutes and usage to the available players in proportion to
    their minutes x positional fit (and take minutes back when a teammate
    returns). How much of the textbook redistribution actually shows up is
    calibrated on the training seasons."""

    def fit(self, df):
        super().fit(df)
        m, r = self._parts(df, self.k)
        X = np.c_[m * r, df.redist_min * r, df.ret_redist_min * r, df.redist_usg]
        self.lin = Ridge(alpha=1.0).fit(np.nan_to_num(X), df.fpts)
        return self

    def predict(self, df):
        m, r = self._parts(df, self.k)
        X = np.c_[m * r, df.redist_min * r, df.ret_redist_min * r, df.redist_usg]
        return self.lin.predict(np.nan_to_num(X))


class WOWY:
    """With-or-without-you: his recent level plus how he actually did this
    season in games without that specific absent teammate vs. with him
    (shrunk toward zero when there are few such games). Weight fit on train."""

    def fit(self, df):
        X = df[["fpts_ewm4", "wowy_fresh"]].fillna(0).to_numpy()
        self.lin = Ridge(alpha=1.0).fit(X, df.fpts)
        return self

    def predict(self, df):
        return self.lin.predict(df[["fpts_ewm4", "wowy_fresh"]].fillna(0).to_numpy())


class TreesAll:
    """Gradient-boosted trees (the Kaggle workhorse) on every feature,
    including the redistribution, with/without and context features."""

    def fit(self, df):
        self.med = df[ALL].astype(float).median()
        self.m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05,
                                               max_leaf_nodes=31, min_samples_leaf=80,
                                               l2_regularization=1.0, random_state=0)
        self.m.fit(df[ALL].astype(float).fillna(self.med), df.fpts)
        return self

    def predict(self, df):
        return self.m.predict(df[ALL].astype(float).fillna(self.med))


class NeuralNet:
    """A small feed-forward neural network (2 hidden layers) on every feature."""

    def fit(self, df):
        from sklearn.neural_network import MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.med = df[ALL].astype(float).median()
        self.m = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=200,
            random_state=0))
        self.m.fit(df[ALL].astype(float).fillna(self.med), df.fpts)
        return self

    def predict(self, df):
        return self.m.predict(df[ALL].astype(float).fillna(self.med))


class Stack:
    """Ensemble: average of trees, neural net and usage redistribution."""

    def fit(self, df):
        self.parts = [TreesAll().fit(df), NeuralNet().fit(df), UsageRedistribution().fit(df)]
        return self

    def predict(self, df):
        return np.mean([p.predict(df) for p in self.parts], axis=0)


# ---------------------------------------------------------------------------
# Round 3: minutes x fantasy points per minute, learned separately.

RATE_EXTRA = ["fpm_ewm4", "fpm_ewm8", "fpm_rate", "last_rate"]


def _with_rates(df):
    df = df.copy()
    for h in (4, 8):
        df[f"fpm_ewm{h}"] = df[f"fpts_ewm{h}"] / df[f"min_ewm{h}"].clip(lower=1)
    return df


def _hgb(**kw):
    return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=80, l2_regularization=1.0,
                                         random_state=0, **kw)


class MinutesRate:
    """Two models: (1) minutes he will play, (2) fantasy points per minute
    when he plays, weighted by minutes so 3-minute cameos don't dominate.
    Points = minutes x rate. `weight` up-weights the current season's games
    when the live agent retrains on them."""

    cols = ALL + RATE_EXTRA

    def fit(self, df, weight=None):
        df = _with_rates(df)
        w = np.ones(len(df)) if weight is None else np.asarray(weight, float)
        self.med = df[self.cols].astype(float).median()
        X = df[self.cols].astype(float).fillna(self.med)
        self.mins = _hgb().fit(X, df.minutes, sample_weight=w)
        played = (df.minutes >= 6).to_numpy()
        fpm = (df.fpts / df.minutes.clip(lower=1)).to_numpy()
        self.rate = _hgb().fit(X[played], fpm[played],
                               sample_weight=(w * df.minutes.to_numpy())[played])
        return self

    def parts(self, df):
        X = _with_rates(df)[self.cols].astype(float).fillna(self.med)
        return np.clip(self.mins.predict(X), 0, 48), self.rate.predict(X)

    def predict(self, df):
        m, r = self.parts(df)
        return m * r
