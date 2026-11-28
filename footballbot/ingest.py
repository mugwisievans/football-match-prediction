"""Turn raw downloads into normalised tables in SQLite.

Tables
- matches:  played league Matches (one row per Match, all Covered divisions)
- fixtures: upcoming league Fixtures with pre-match odds where available
- other_matches: cup / European Matches used only for Freshness (see wiki.py)
"""
from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

MATCH_COLS = [
    "match_id", "division", "season", "date", "time", "home", "away",
    "hg", "ag", "hs", "as_", "hst", "ast", "hxg", "axg",
    # pre-closing odds (market average)
    "odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25",
    # closing odds (market average; Pinnacle fallback for older seasons)
    "close_h", "close_d", "close_a", "close_o25", "close_u25",
]

EXTRA_FIXTURE_LEAGUES = {
    ("Austria", "Bundesliga"): "AUT", ("Denmark", "Superliga"): "DNK",
    ("Finland", "Veikkausliiga"): "FIN", ("Ireland", "Premier Division"): "IRL",
    ("Norway", "Eliteserien"): "NOR", ("Poland", "Ekstraklasa"): "POL",
    ("Romania", "Liga 1"): "ROU", ("Romania", "Liga I"): "ROU",
    ("Sweden", "Allsvenskan"): "SWE", ("Switzerland", "Super League"): "SWZ",
}


def read_fd_csv(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip", low_memory=False)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    return df.dropna(how="all")


def _first(df: pd.DataFrame, *names: str) -> pd.Series:
    """First non-null value across candidate columns (headers vary by season)."""
    out = pd.Series(np.nan, index=df.index, dtype="float64")
    for n in names:
        if n in df.columns:
            out = out.fillna(pd.to_numeric(df[n], errors="coerce"))
    return out


def _dates(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(s, format="%d/%m/%y", errors="coerce")
    return d.fillna(d2).dt.strftime("%Y-%m-%d")


def _odds_block(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "odds_h": _first(df, "AvgH", "BbAvH", "B365H", "PSH"),
        "odds_d": _first(df, "AvgD", "BbAvD", "B365D", "PSD"),
        "odds_a": _first(df, "AvgA", "BbAvA", "B365A", "PSA"),
        "odds_o25": _first(df, "Avg>2.5", "BbAv>2.5", "B365>2.5"),
        "odds_u25": _first(df, "Avg<2.5", "BbAv<2.5", "B365<2.5"),
        "close_h": _first(df, "AvgCH", "B365CH", "PSCH"),
        "close_d": _first(df, "AvgCD", "B365CD", "PSCD"),
        "close_a": _first(df, "AvgCA", "B365CA", "PSCA"),
        "close_o25": _first(df, "AvgC>2.5", "B365C>2.5", "PC>2.5"),
        "close_u25": _first(df, "AvgC<2.5", "B365C<2.5", "PC<2.5"),
    }


def parse_main(path: Path, division: str, season: int) -> pd.DataFrame:
    df = read_fd_csv(path)
    if "HomeTeam" not in df.columns:
        return pd.DataFrame(columns=MATCH_COLS)
    out = pd.DataFrame({
        "division": division, "season": season,
        "date": _dates(df["Date"]),
        "time": df["Time"] if "Time" in df.columns else None,
        "home": df["HomeTeam"].astype(str).str.strip(),
        "away": df["AwayTeam"].astype(str).str.strip(),
        "hg": _first(df, "FTHG", "HG"), "ag": _first(df, "FTAG", "AG"),
        "hs": _first(df, "HS"), "as_": _first(df, "AS"),
        "hst": _first(df, "HST"), "ast": _first(df, "AST"),
        "hxg": _first(df, "HxG"), "axg": _first(df, "AxG"),
        **_odds_block(df),
    })
    return out.dropna(subset=["date", "hg", "ag"])


def _season_from_extra(s: str, calendar_year: bool) -> int:
    s = str(s)
    return int(s[:4])


def parse_extra(path: Path, division: str, calendar_year: bool) -> pd.DataFrame:
    df = read_fd_csv(path)
    out = pd.DataFrame({
        "division": division,
        "season": df["Season"].map(lambda s: _season_from_extra(s, calendar_year)),
        "date": _dates(df["Date"]),
        "time": df.get("Time"),
        "home": df["Home"].astype(str).str.strip(),
        "away": df["Away"].astype(str).str.strip(),
        "hg": _first(df, "HG"), "ag": _first(df, "AG"),
        **_odds_block(df),
    })
    out = out[out["season"] >= config.FIRST_SEASON]
    return out.dropna(subset=["date", "hg", "ag"])


def parse_openliga(path: Path, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (played, upcoming) for 3. Liga."""
    data = json.loads(path.read_text(encoding="utf-8"))
    played, upcoming = [], []
    for m in data:
        ts = pd.Timestamp(m["matchDateTimeUTC"])
        row = {
            "division": "D3", "season": season,
            "date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M"),
            "home": m["team1"]["teamName"], "away": m["team2"]["teamName"],
        }
        final = [r for r in m.get("matchResults") or [] if r.get("resultTypeID") == 2]
        if m.get("matchIsFinished") and final:
            row["hg"] = final[0]["pointsTeam1"]
            row["ag"] = final[0]["pointsTeam2"]
            played.append(row)
        elif not m.get("matchIsFinished"):
            upcoming.append(row)
    return pd.DataFrame(played), pd.DataFrame(upcoming)


def parse_fixtures() -> pd.DataFrame:
    frames = []
    main = config.RAW / "fd" / "fixtures.csv"
    covered = {d.code for d in config.DIVISIONS}
    if main.exists():
        df = read_fd_csv(main)
        df = df[df["Div"].isin(covered)]
        frames.append(pd.DataFrame({
            "division": df["Div"], "date": _dates(df["Date"]), "time": df.get("Time"),
            "home": df["HomeTeam"].str.strip(), "away": df["AwayTeam"].str.strip(),
            **{k: v for k, v in _odds_block(df).items() if k.startswith("odds_")},
        }))
    extra = config.RAW / "fd" / "new_league_fixtures.csv"
    if extra.exists():
        df = read_fd_csv(extra)
        codes = [EXTRA_FIXTURE_LEAGUES.get((c, l)) for c, l in zip(df["Country"], df["League"])]
        df = df.assign(_code=codes).dropna(subset=["_code"])
        if len(df):
            frames.append(pd.DataFrame({
                "division": df["_code"], "date": _dates(df["Date"]), "time": df.get("Time"),
                "home": df["Home"].str.strip(), "away": df["Away"].str.strip(),
                **{k: v for k, v in _odds_block(df).items() if k.startswith("odds_")},
            }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def build_matches() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames, upcoming = [], []
    for div in config.DIVISIONS:
        if div.source == "main":
            for y in range(config.FIRST_SEASON, config.CURRENT_SEASON + 1):
                from .fetch import season_code
                p = config.RAW / "fd" / season_code(y) / f"{div.code}.csv"
                if p.exists():
                    frames.append(parse_main(p, div.code, y))
        elif div.source == "extra":
            p = config.RAW / "fd" / "new" / f"{div.code}.csv"
            if p.exists():
                frames.append(parse_extra(p, div.code, div.calendar_year))
        elif div.source == "openliga":
            for y in range(config.FIRST_SEASON, config.CURRENT_SEASON + 1):
                p = config.RAW / "openliga" / f"bl3_{y}.json"
                if p.exists():
                    played, up = parse_openliga(p, y)
                    frames.append(played)
                    if y == config.CURRENT_SEASON:
                        upcoming.append(up)
    matches = pd.concat(frames, ignore_index=True)
    for c in MATCH_COLS:
        if c not in matches.columns:
            matches[c] = np.nan
    matches = matches.drop_duplicates(["division", "date", "home", "away"])
    matches = matches.sort_values(["date", "division", "home"]).reset_index(drop=True)
    matches["match_id"] = (matches["division"] + "|" + matches["date"] + "|"
                           + matches["home"] + "|" + matches["away"])
    matches[["hg", "ag"]] = matches[["hg", "ag"]].astype(int)

    fixtures = parse_fixtures()
    if upcoming:
        fixtures = pd.concat([fixtures, *upcoming], ignore_index=True)
    if len(fixtures):
        fixtures = fixtures.dropna(subset=["date"])
        fixtures["match_id"] = (fixtures["division"] + "|" + fixtures["date"] + "|"
                                + fixtures["home"] + "|" + fixtures["away"])
        fixtures = fixtures[~fixtures["match_id"].isin(matches["match_id"])]
        fixtures = fixtures.drop_duplicates("match_id")
    return matches[MATCH_COLS], fixtures


def connect() -> sqlite3.Connection:
    config.DATA.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(config.DB_PATH)


def ingest(log=print) -> None:
    matches, fixtures = build_matches()
    with connect() as con:
        matches.to_sql("matches", con, if_exists="replace", index=False)
        fixtures.to_sql("fixtures", con, if_exists="replace", index=False)
    log(f"ingest: {len(matches):,} played Matches, {len(fixtures)} upcoming Fixtures")
