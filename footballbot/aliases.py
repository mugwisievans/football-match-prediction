"""Team-name alias table: Wikipedia team -> our league (football-data.co.uk /
OpenLigaDB) team name, per country.

aliases.csv is seeded automatically (normalise + abbreviation expansion +
one-to-one greedy fuzzy matching within a country). Rows with confirmed=1 are
hand-checked and always win; set our_team blank with confirmed=1 to block a
wrong match.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

import pandas as pd

from . import config, ingest

THRESHOLD = 0.82

# football-data.co.uk abbreviations -> words Wikipedia uses
EXPAND = {
    "man united": "manchester united", "man city": "manchester city",
    "nott m forest": "nottingham forest", "sheffield weds": "sheffield wednesday",
    "sheffield united": "sheffield united", "west brom": "west bromwich albion",
    "wolves": "wolverhampton wanderers", "qpr": "queens park rangers",
    "ath madrid": "atletico madrid", "ath bilbao": "athletic bilbao", "sociedad": "real sociedad",
    "vallecano": "rayo vallecano", "espanol": "espanyol", "betis": "real betis",
    "celta": "celta vigo", "la coruna": "deportivo la coruna", "sp gijon": "sporting gijon",
    "m gladbach": "borussia monchengladbach", "ein frankfurt": "eintracht frankfurt",
    "fc koln": "koln", "dortmund": "borussia dortmund", "leverkusen": "bayer leverkusen",
    "bayern munich": "bayern munich", "hertha": "hertha bsc", "greuther furth": "greuther furth",
    "inter": "internazionale", "milan": "milan", "paris sg": "paris saint germain",
    "st etienne": "saint etienne", "sp lisbon": "sporting cp", "sp braga": "braga",
    "guimaraes": "vitoria guimaraes", "psv eindhoven": "psv eindhoven",
    "st gilloise": "union saint gilloise", "st truiden": "sint truiden",
    "olympiakos": "olympiacos", "paok": "paok", "aek": "aek athens",
    "dundee united": "dundee united", "st johnstone": "st johnstone", "st mirren": "st mirren",
    "hearts": "heart of midlothian", "hibernian": "hibernian", "inverness c": "inverness caledonian thistle",
}

DROP = {"fc", "f", "c", "cf", "afc", "sc", "ac", "sv", "cd", "ud", "rc", "sd", "club", "de", "calcio",
        "ssc", "as", "us", "ss", "sk", "fk", "bk", "if", "ik", "ff", "kv", "krc", "rsc", "vfb", "vfl",
        "tsg", "fsv", "the", "and", "1", "football", "sad", "jk", "ogc", "losc", "acf", "bc", "rcd"}
RESERVE = re.compile(r"\b(?:u ?2[0-3]|u ?19|under ?2[0-3]s?|ii|b|reserves?|women|academy)\b", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = EXPAND.get(s, s)
    toks = [t for t in s.split() if t not in DROP and not re.fullmatch(r"\d+", t)]
    return " ".join(toks)


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if short and short <= long_:
        r = max(r, 0.75 + 0.25 * len(" ".join(sorted(short))) / max(len(a), len(b)))
    return r


def our_teams() -> pd.DataFrame:
    with ingest.connect() as con:
        m = pd.read_sql("select division, home as team, max(season) as last from matches group by 1, 2", con)
    m["country"] = m["division"].map({d.code: d.country for d in config.DIVISIONS})
    # football-data.co.uk and OpenLigaDB spell the same club differently, so match each separately
    m["source"] = m["division"].map({d.code: "openliga" if d.source == "openliga" else "fd"
                                     for d in config.DIVISIONS})
    return m.groupby(["country", "source", "team"], as_index=False)["last"].max()


def ensure_aliases(raw: pd.DataFrame, log=print) -> dict[str, list[str]]:
    ours = our_teams()
    covered = set(ours["country"])
    wiki = pd.concat([
        raw[["country1", "team1_title", "team1"]].set_axis(["country", "title", "name"], axis=1),
        raw[["country2", "team2_title", "team2"]].set_axis(["country", "title", "name"], axis=1),
    ]).dropna(subset=["country"])
    wiki = wiki[wiki["country"].isin(covered)]
    wiki["title"] = wiki["title"].fillna(wiki["name"])
    wiki = wiki.drop_duplicates(["country", "title"])
    wiki = wiki[~wiki["title"].str.contains(RESERVE) & ~wiki["name"].str.contains(RESERVE)]

    prev = pd.read_csv(config.ALIASES_PATH, dtype=str).fillna("") if config.ALIASES_PATH.exists() \
        else pd.DataFrame(columns=["country", "wiki_title", "our_team", "score", "confirmed"])
    confirmed = prev[prev["confirmed"] == "1"]
    fixed = {(r.country, r.wiki_title): r.our_team for r in confirmed.itertuples()}

    rows = []
    for (country, source), cand_df in ours.groupby(["country", "source"]):
        w = wiki[wiki["country"] == country]
        if not len(w):
            continue
        cands = cand_df["team"].tolist()
        used = {v for (c, _), v in fixed.items() if c == country and v in cands}
        pairs = []
        for r in w.itertuples():
            if (country, r.title) in fixed:
                continue
            for t in cands:
                if t in used:
                    continue
                s = max(similarity(r.title, t), similarity(r.name, t))
                if s >= 0.6:
                    pairs.append((s, r.title, t))
        pairs.sort(reverse=True)
        taken_w, taken_o, best = set(), set(used), {}
        for s, wt, t in pairs:
            if wt in best:
                continue
            if s >= THRESHOLD and wt not in taken_w and t not in taken_o:
                best[wt] = (t, s)
                taken_w.add(wt)
                taken_o.add(t)
        for r in w.itertuples():
            if (country, r.title) in fixed:
                continue
            if r.title in best:
                t, s = best[r.title]
                rows.append({"country": country, "wiki_title": r.title, "our_team": t,
                             "score": f"{s:.2f}", "confirmed": "0"})
    rows += [{"country": c, "wiki_title": t, "our_team": o, "score": "", "confirmed": "1"}
             for (c, t), o in fixed.items()]
    out = pd.DataFrame(rows).drop_duplicates(["country", "wiki_title", "our_team"])
    out = out.sort_values(["country", "our_team", "wiki_title"])
    out.to_csv(config.ALIASES_PATH, index=False, encoding="utf-8")
    mapped = out[out["our_team"] != ""]
    log(f"aliases: {len(mapped)} Wikipedia teams mapped ({(out['confirmed'] == '1').sum()} hand-confirmed); "
        f"review {config.ALIASES_PATH.name}")
    # check Covered teams with no alias at all (top flights only, most recent season)
    amap: dict[str, list[str]] = {}
    for r in mapped.itertuples():
        amap.setdefault(f"{r.country}|{r.wiki_title}", []).append(r.our_team)
    return amap
