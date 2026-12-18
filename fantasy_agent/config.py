"""Loads config.yaml and the secrets kept in environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Config:
    league_id: int
    year: int
    team_id: int
    protected: list = field(default_factory=list)
    punt: list = field(default_factory=list)
    max_moves: int = 2
    drop_pool_size: int = 3
    min_week_gain: float = 0.0
    free_agent_pool: int = 150
    week_ends_on: str = "sunday"
    count_today: bool = True
    projections: bool = True  # minutes x FP/min model for points per game (points leagues)
    blend: dict = field(default_factory=dict)
    opportunity: dict = field(default_factory=dict)
    claude: dict = field(default_factory=dict)

    # secrets, from the environment
    espn_s2: str | None = None
    swid: str | None = None
    discord_webhook: str | None = None


DEFAULT_BLEND = {
    "stream": {"last_7": 0.45, "last_15": 0.30, "total": 0.25},
    "ros": {"last_15": 0.20, "last_30": 0.30, "total": 0.50},
}
DEFAULT_OPPORTUNITY = {"min_rotation_mpg": 15, "share_of_vacated": 0.10, "max_bump": 10}
DEFAULT_CLAUDE = {"enabled": True, "model": "claude-opus-5-5", "effort": "medium"}


def load_config(path: str | Path = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    cfg = Config(**raw)
    cfg.blend = {**DEFAULT_BLEND, **(cfg.blend or {})}
    cfg.opportunity = {**DEFAULT_OPPORTUNITY, **(cfg.opportunity or {})}
    cfg.claude = {**DEFAULT_CLAUDE, **(cfg.claude or {})}
    cfg.espn_s2 = os.environ.get("ESPN_S2") or None
    cfg.swid = os.environ.get("ESPN_SWID") or None
    cfg.discord_webhook = os.environ.get("DISCORD_WEBHOOK_URL") or None
    return cfg
