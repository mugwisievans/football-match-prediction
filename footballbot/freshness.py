"""Freshness: days since a team's last Match in any Competition, and how many
Matches it played in the last CONGESTION_WINDOW days.

Schedule = league Matches (played + upcoming Fixtures) + other_matches (cups and
European Competitions, already mapped to our team names by wiki.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def team_key(country: str, team: str) -> str:
    return f"{country}|{team}"


def build_schedule(matches: pd.DataFrame, fixtures: pd.DataFrame | None,
                   other: pd.DataFrame | None) -> pd.DataFrame:
    """Long table: key, date (one row per team per Match)."""
    country = {d.code: d.country for d in config.DIVISIONS}
    frames = []
    for df in (matches, fixtures):
        if df is None or not len(df):
            continue
        c = df["division"].map(country)
        frames.append(pd.DataFrame({"key": c + "|" + df["home"], "date": df["date"]}))
        frames.append(pd.DataFrame({"key": c + "|" + df["away"], "date": df["date"]}))
    if other is not None and len(other):
        frames.append(other[["key", "date"]])
    s = pd.concat(frames, ignore_index=True).dropna()
    s["date"] = pd.to_datetime(s["date"])
    return s.drop_duplicates().sort_values(["key", "date"]).reset_index(drop=True)


def _lookup(schedule: pd.DataFrame, keys: pd.Series, dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """For each (key, date): rest days since previous Match, Matches in prior window."""
    by_key = {k: g["date"].to_numpy() for k, g in schedule.groupby("key")}
    rest = np.full(len(keys), np.nan)
    cong = np.zeros(len(keys))
    win = np.timedelta64(config.CONGESTION_WINDOW, "D")
    for n, (k, d) in enumerate(zip(keys.to_numpy(), pd.to_datetime(dates).to_numpy())):
        arr = by_key.get(k)
        if arr is None:
            continue
        i = np.searchsorted(arr, d)  # matches strictly before d
        if i > 0:
            rest[n] = (d - arr[i - 1]) / np.timedelta64(1, "D")
            cong[n] = i - np.searchsorted(arr, d - win)
    return rest, cong


def add_freshness(df: pd.DataFrame, schedule: pd.DataFrame) -> pd.DataFrame:
    country = df["division"].map({d.code: d.country for d in config.DIVISIONS})
    df = df.copy()
    rh, ch = _lookup(schedule, country + "|" + df["home"], df["date"])
    ra, ca = _lookup(schedule, country + "|" + df["away"], df["date"])
    df["rest_h"], df["rest_a"] = rh, ra
    df["cong_h"], df["cong_a"] = ch, ca
    # first Match of a season (rest > 20 days) is not "short"
    df["short_h"] = (rh <= config.SHORT_REST_DAYS).astype(float)
    df["short_a"] = (ra <= config.SHORT_REST_DAYS).astype(float)
    return df
