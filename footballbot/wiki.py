"""Cup and European Matches from English Wikipedia (CC BY-SA), used only for
Freshness. Pages are fetched slowly, one at a time, and cached; past seasons
are never re-fetched.

Each Match box ({{Football box ...}} or {{#invoke:Football box|main ...}}) gives
date, team1, team2. Team names are mapped to our league names with
aliases.csv (see aliases.py).
"""
from __future__ import annotations

import json
import re
import time
from datetime import date as _date

import pandas as pd
import requests

from . import config, ingest

API = "https://en.wikipedia.org/w/api.php"
CACHE = config.RAW / "wiki"
PAUSE = 2.0

_session = requests.Session()
_session.headers["User-Agent"] = config.USER_AGENT

# country of each fbaicon / flag code used on UEFA pages
FBA = {"ENG": "England", "SCO": "Scotland", "GER": "Germany", "ITA": "Italy", "ESP": "Spain",
       "FRA": "France", "NED": "Netherlands", "BEL": "Belgium", "POR": "Portugal",
       "TUR": "Turkey", "GRE": "Greece", "AUT": "Austria", "DEN": "Denmark", "FIN": "Finland",
       "IRL": "Ireland", "NOR": "Norway", "POL": "Poland", "ROU": "Romania", "SWE": "Sweden",
       "SUI": "Switzerland"}


def _s(y: int) -> str:
    return f"{y}–{(y + 1) % 100:02d}"


def competitions(y: int) -> list[tuple[str, str | None, list[str]]]:
    """(competition, country or None for UEFA, candidate page titles) for season y."""
    s = _s(y)
    out = []
    phases_old = ["qualifying phase and play-off round", "group stage", "knockout phase"]
    phases_new = ["qualifying phase and play-off round", "league phase", "knockout phase"]
    phases = phases_new if y >= 2024 else phases_old
    for comp, names in [("UCL", ["UEFA Champions League"]),
                        ("UEL", ["UEFA Europa League"]),
                        ("UECL", ["UEFA Conference League", "UEFA Europa Conference League"])]:
        if comp == "UECL" and y < 2021:
            continue
        for ph in phases:
            out.append((comp, None, [f"{s} {n} {ph}" for n in names]))
    cups = [
        ("FA Cup", "England", [f"{s} FA Cup"]),
        ("EFL Cup", "England", [f"{s} EFL Cup", f"{s} Football League Cup"]),
        ("Copa del Rey", "Spain", [f"{s} Copa del Rey"]),
        ("Coppa Italia", "Italy", [f"{s} Coppa Italia"]),
        ("Coupe de France", "France", [f"{s} Coupe de France"]),
        ("Coupe de la Ligue", "France", [f"{s} Coupe de la Ligue"]),
        ("DFB-Pokal", "Germany", [f"{s} DFB-Pokal"]),
        ("KNVB Cup", "Netherlands", [f"{s} KNVB Cup"]),
        ("Taca de Portugal", "Portugal", [f"{s} Taça de Portugal"]),
        ("Scottish Cup", "Scotland", [f"{s} Scottish Cup"]),
        ("Scottish League Cup", "Scotland", [f"{s} Scottish League Cup"]),
        ("Belgian Cup", "Belgium", [f"{s} Belgian Cup"]),
        ("Turkish Cup", "Turkey", [f"{s} Turkish Cup"]),
    ]
    if y < 2020:  # Coupe de la Ligue ended in 2020
        pass
    else:
        cups = [c for c in cups if c[0] != "Coupe de la Ligue"]
    out += cups
    return out


def _cache_path(title: str):
    safe = re.sub(r"[^\w\-]+", "_", title)
    return CACHE / f"{safe}.json"


def fetch_page(title: str, refresh: bool) -> str | None:
    p = _cache_path(title)
    if p.exists() and not refresh:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d.get("wikitext")
    CACHE.mkdir(parents=True, exist_ok=True)
    params = dict(action="parse", page=title, prop="wikitext", format="json",
                  redirects=1, formatversion=2, maxlag=5)
    for attempt in range(5):
        r = _session.get(API, params=params, timeout=60)
        if r.status_code == 429 or "maxlag" in r.text[:200]:
            time.sleep(10 * (attempt + 1))
            continue
        r.raise_for_status()
        j = r.json()
        time.sleep(PAUSE)
        if "error" in j:
            p.write_text(json.dumps({"missing": True}), encoding="utf-8")
            return None
        w = j["parse"]["wikitext"]
        p.write_text(json.dumps({"title": j["parse"]["title"], "wikitext": w}), encoding="utf-8")
        return w
    raise RuntimeError(f"Wikipedia rate limit on {title}")


def _current(y: int) -> bool:
    return y >= config.CURRENT_SEASON


def fetch_all(log=print) -> None:
    n_pages = 0
    for y in range(config.FIRST_SEASON, config.CURRENT_SEASON + 1):
        for comp, country, titles in competitions(y):
            for t in titles:
                w = fetch_page(t, refresh=_current(y))
                n_pages += 1
                if w:
                    break
    log(f"wikipedia: {n_pages} page lookups (cached where possible)")
    build_other_matches(log)


# --- parsing --------------------------------------------------------------------
def _boxes(w: str) -> list[str]:
    """Extract balanced Football box templates."""
    out = []
    for m in re.finditer(r"\{\{\s*(?:Football box(?: collapsible)?|#invoke:\s*Football box\s*\|\s*main)",
                         w, flags=re.I):
        i, depth = m.start(), 0
        j = i
        while j < len(w) - 1:
            if w[j:j + 2] == "{{":
                depth += 1
                j += 2
                continue
            if w[j:j + 2] == "}}":
                depth -= 1
                j += 2
                if depth == 0:
                    break
                continue
            j += 1
        out.append(w[i:j])
    return out


def _field(box: str, name: str) -> str:
    m = re.search(r"\|\s*" + name + r"\s*=(.*?)(?=\n\s*\||\}\}\s*$)", box, flags=re.S)
    return m.group(1).strip() if m else ""


_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}


def parse_date(s: str) -> str | None:
    m = re.search(r"\{\{\s*start date[^}]*?\|\s*(\d{4})\s*\|\s*(\d{1,2})\s*\|\s*(\d{1,2})", s, re.I)
    if m:
        y, mo, d = map(int, m.groups())
        return f"{y:04d}-{mo:02d}-{d:02d}"
    s2 = re.sub(r"\[\[|\]\]|\{\{[^}]*\}\}|<[^>]+>", " ", s)
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", s2)
    if m and m.group(2).lower() in _MONTHS:
        return f"{int(m.group(3)):04d}-{_MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}"
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})", s2)
    if m and m.group(1).lower() in _MONTHS:
        return f"{int(m.group(3)):04d}-{_MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
    return None


def parse_team(s: str) -> tuple[str | None, str | None, str | None]:
    """-> (wiki title, display name, fbaicon country)."""
    cty = None
    m = re.search(r"\{\{\s*(?:fbaicon|fbicon|flagicon)\s*\|\s*([A-Z]{3})", s, re.I)
    if m:
        cty = FBA.get(m.group(1).upper())
    m = re.search(r"\[\[([^\]|#]+)(?:\|([^\]]+))?\]\]", s)
    if not m:
        plain = re.sub(r"\{\{[^}]*\}\}|<[^>]+>|'''?|\(\d+\)", "", s).strip()
        return (None, plain or None, cty)
    title = m.group(1).strip()
    disp = (m.group(2) or title).strip()
    return title, disp, cty


def parse_page(w: str, competition: str, country: str | None) -> list[dict]:
    rows = []
    for b in _boxes(w):
        d = parse_date(_field(b, "date"))
        t1, n1, c1 = parse_team(_field(b, "team1"))
        t2, n2, c2 = parse_team(_field(b, "team2"))
        if not d or not (n1 and n2):
            continue
        score = re.sub(r"<[^>]+>|\{\{[^}]*\}\}", "", _field(b, "score")).strip()
        rows.append({"competition": competition, "date": d,
                     "team1_title": t1, "team1": n1, "country1": c1 or country,
                     "team2_title": t2, "team2": n2, "country2": c2 or country,
                     "score": score})
    return rows


def parse_all() -> pd.DataFrame:
    rows = []
    for y in range(config.FIRST_SEASON, config.CURRENT_SEASON + 1):
        for comp, country, titles in competitions(y):
            for t in titles:
                p = _cache_path(t)
                if not p.exists():
                    continue
                d = json.loads(p.read_text(encoding="utf-8"))
                if d.get("wikitext"):
                    for r in parse_page(d["wikitext"], comp, country):
                        r["season"] = y
                        r["page"] = d["title"]
                        rows.append(r)
                    break
    df = pd.DataFrame(rows)
    if len(df):
        df = df.drop_duplicates(["competition", "date", "team1", "team2"])
    return df


def build_other_matches(log=print) -> pd.DataFrame:
    """Map Wikipedia teams to our names and store one row per (team key, date)."""
    from . import aliases
    raw = parse_all()
    if not len(raw):
        log("wikipedia: no Matches parsed")
        return raw
    amap = aliases.ensure_aliases(raw, log=log)
    long = pd.concat([
        raw.rename(columns={"team1_title": "title", "team1": "name", "country1": "country"})
        [["competition", "season", "date", "title", "name", "country"]],
        raw.rename(columns={"team2_title": "title", "team2": "name", "country2": "country"})
        [["competition", "season", "date", "title", "name", "country"]],
    ])
    long["wiki_key"] = long["country"].fillna("") + "|" + long["title"].fillna(long["name"])
    long["ours"] = long["wiki_key"].map(amap)
    hit = long.dropna(subset=["ours"]).explode("ours")
    other = pd.DataFrame({"key": hit["country"] + "|" + hit["ours"], "date": hit["date"],
                          "competition": hit["competition"], "season": hit["season"]})
    with ingest.connect() as con:
        other.to_sql("other_matches", con, if_exists="replace", index=False)
    log(f"wikipedia: {len(raw):,} cup/European Matches parsed; {len(other):,} team-dates "
        f"mapped to Covered-division teams")
    return other


def load_other_matches() -> pd.DataFrame | None:
    with ingest.connect() as con:
        try:
            return pd.read_sql("select * from other_matches", con)
        except Exception:
            return None
