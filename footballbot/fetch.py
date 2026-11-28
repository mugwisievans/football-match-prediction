"""Downloads. Run by hand only (`python -m footballbot fetch`) until Football-Data
confirms automated personal use is fine (see "Data and terms" in the README).

Past seasons are cached forever; the current season and fixture files are
re-downloaded on every fetch.
"""
from __future__ import annotations

import time
from pathlib import Path

import requests

from . import config

FD = "https://www.football-data.co.uk"
OPENLIGA = "https://api.openligadb.de"

_session = requests.Session()
_session.headers["User-Agent"] = config.USER_AGENT


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def _get(url: str, dest: Path, *, refresh: bool, pause: float = 0.5) -> Path | None:
    if dest.exists() and not refresh:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        r = _session.get(url, timeout=60)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        dest.write_bytes(r.content)
        time.sleep(pause)
        return dest
    raise RuntimeError(f"rate-limited fetching {url}")


def fetch_football_data(log=print) -> None:
    raw = config.RAW / "fd"
    for div in config.DIVISIONS:
        if div.source == "main":
            for y in range(config.FIRST_SEASON, config.CURRENT_SEASON + 1):
                sc = season_code(y)
                p = _get(f"{FD}/mmz4281/{sc}/{div.code}.csv", raw / sc / f"{div.code}.csv",
                         refresh=(y == config.CURRENT_SEASON))
                if p is None:
                    log(f"  missing {div.code} {sc}")
        elif div.source == "extra":
            _get(f"{FD}/new/{div.code}.csv", raw / "new" / f"{div.code}.csv", refresh=True)
    _get(f"{FD}/fixtures.csv", raw / "fixtures.csv", refresh=True)
    _get(f"{FD}/new_league_fixtures.csv", raw / "new_league_fixtures.csv", refresh=True)
    log("football-data.co.uk: done")


def fetch_openliga(log=print) -> None:
    raw = config.RAW / "openliga"
    for y in range(config.FIRST_SEASON, config.CURRENT_SEASON + 1):
        _get(f"{OPENLIGA}/getmatchdata/bl3/{y}", raw / f"bl3_{y}.json",
             refresh=(y >= config.CURRENT_SEASON - 0))
    log("OpenLigaDB 3. Liga: done")


def fetch_all(include_wikipedia: bool = True, log=print) -> None:
    fetch_football_data(log)
    fetch_openliga(log)
    if include_wikipedia:
        from . import wiki
        wiki.fetch_all(log)
