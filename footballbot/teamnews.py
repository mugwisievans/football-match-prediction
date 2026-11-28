"""Manual team news: the user records Key players who will miss a Fixture.

teamnews.csv columns: added, team, player, role, importance, until, note
- role: attack | midfield | defence | keeper
- importance: star | regular
- until: last date (YYYY-MM-DD) the absence applies; blank = 7 days from added

The multipliers in config.TEAMNEWS_IMPACT are the user's judgement, not
fitted from data (no free player data exists).
"""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from . import config

COLS = ["added", "team", "player", "role", "importance", "until", "note"]


def load() -> pd.DataFrame:
    if not config.TEAMNEWS_PATH.exists():
        return pd.DataFrame(columns=COLS)
    return pd.read_csv(config.TEAMNEWS_PATH, dtype=str).fillna("")


def save(df: pd.DataFrame) -> None:
    df[COLS].to_csv(config.TEAMNEWS_PATH, index=False, encoding="utf-8")


def add(team: str, player: str, role: str = "attack", importance: str = "star",
        until: str = "", note: str = "", today: date | None = None) -> dict:
    role, importance = role.lower(), importance.lower()
    if (role, importance) not in config.TEAMNEWS_IMPACT:
        raise ValueError(f"role must be attack/midfield/defence/keeper and importance star/regular")
    today = today or date.today()
    row = {"added": today.isoformat(), "team": team, "player": player, "role": role,
           "importance": importance, "until": until or (today + timedelta(days=7)).isoformat(),
           "note": note}
    df = pd.concat([load(), pd.DataFrame([row])], ignore_index=True)
    save(df)
    return row


def clear(team: str, player: str | None = None) -> int:
    df = load()
    mask = df["team"].str.lower() == team.lower()
    if player:
        mask &= df["player"].str.lower() == player.lower()
    save(df[~mask])
    return int(mask.sum())


def active(on: str) -> pd.DataFrame:
    df = load()
    if not len(df):
        return df
    return df[(df["added"] <= on) & (df["until"] >= on)]


def multipliers(team: str, on: str, news: pd.DataFrame | None = None) -> tuple[tuple[float, float], list[str]]:
    """-> ((attack multiplier, conceded multiplier), notes) for a team on a date."""
    news = active(on) if news is None else news
    att, conc, notes = 1.0, 1.0, []
    if len(news):
        for r in news[news["team"].str.lower() == team.lower()].itertuples():
            a, c = config.TEAMNEWS_IMPACT[(r.role, r.importance)]
            att *= a
            conc *= c
            notes.append(f"{r.player} out ({r.importance} {r.role})")
    return (att, conc), notes
