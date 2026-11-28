"""Matchday brief: full Markdown + CSV, plus a short highlights text for Telegram."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import config, predict

SEL = {"h": "Home", "d": "Draw", "a": "Away", "o25": "Over 2.5", "u25": "Under 2.5"}


def _pct(x) -> str:
    return "–" if pd.isna(x) else f"{x:.0%}"


def _rest(x) -> str:
    return "?" if pd.isna(x) else f"{int(x)}d"


def value_picks(preds: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    rows = []
    for r in preds.itertuples():
        if not config.DIV_BY_CODE[r.division].paper_bets:
            continue
        for s in SEL:
            e = getattr(r, f"edge_{s}")
            if pd.notna(e) and e >= config.EDGE_THRESHOLD:
                rows.append({"match": f"{r.home} v {r.away}", "division": r.division, "date": r.date,
                             "pick": SEL[s], "odds": getattr(r, f"odds_{s}"), "edge": e})
    df = pd.DataFrame(rows)
    return df.sort_values("edge", ascending=False).head(n) if len(df) else df


def _match_line(r) -> str:
    news = f" · ⚠️ {r.news}" if r.news else ""
    return (f"| {r.date} {r.time or ''} | {r.home} v {r.away} | {_pct(r.p_home)} / {_pct(r.p_draw)} / "
            f"{_pct(r.p_away)} | {r.top_scores} | {_pct(r.p_over25)} | {_pct(r.p_btts)} | "
            f"{r.exp_home:.2f}–{r.exp_away:.2f} | {_rest(r.rest_h)} / {_rest(r.rest_a)} | "
            f"{r.form_h or '–'} / {r.form_a or '–'}{news} |")


HEADER = ("| Kickoff | Match | Home / Draw / Away | Likely scores | Over 2.5 | BTTS | Exp. goals | "
          "Rest | Form (last 5) |\n|---|---|---|---|---|---|---|---|---|")


def is_favourite(r) -> bool:
    return any(t.lower() in (r.home.lower(), r.away.lower()) for t in config.FAVOURITE_TEAMS)


def write(preds: pd.DataFrame, today: date | None = None) -> str:
    today = today or date.today()
    config.REPORTS.mkdir(exist_ok=True)
    paper = predict.paper_summary()
    lines = [f"# Matchday brief — {today:%A %d %B %Y}", "",
             f"{len(preds)} Predictions across {preds['division'].nunique() if len(preds) else 0} Divisions. "
             f"All Tier B (results, shots, odds, Freshness). Model: `{config.DEFAULT_VARIANT}`.", "",
             f"**Paper record:** {paper.get('settled', 0)} settled bets, profit {paper.get('profit', 0):+.2f} units"
             + (f", ROI {paper['roi']:+.1%}" if pd.notna(paper.get('roi')) else "")
             + f", {paper.get('open', 0)} open. Real money stays off until the Success gate.", ""]

    fav = preds[preds.apply(is_favourite, axis=1)] if len(preds) else preds
    lines += ["## ⭐ Favourite team", ""]
    if len(fav):
        lines += [HEADER] + [_match_line(r) for r in fav.itertuples()]
    else:
        lines += [f"No {', '.join(config.FAVOURITE_TEAMS)} Fixture in this window."]
    lines += [""]

    vp = value_picks(preds)
    lines += [f"## Value picks (Edge ≥ {config.EDGE_THRESHOLD:.0%}, paper only)", ""]
    if len(vp):
        lines += ["| Date | Match | Div | Pick | Odds | Edge |", "|---|---|---|---|---|---|"]
        lines += [f"| {r.date} | {r.match} | {r.division} | {r.pick} | {r.odds:.2f} | {r.edge:+.1%} |"
                  for r in vp.itertuples()]
        lines += ["", "_The backtest shows these Edges mostly do not survive: the bookmaker's odds are "
                  "usually better calibrated than the model. Treat them as the bot's paper experiment._"]
    else:
        lines += ["None today."]
    lines += [""]

    for code in [d.code for d in config.DIVISIONS]:
        g = preds[preds["division"] == code]
        if not len(g):
            continue
        lines += [f"## {config.DIV_BY_CODE[code].name}", "", HEADER] + [_match_line(r) for r in g.itertuples()]
        h2h = [f"- {r.home} v {r.away}: {r.h2h}" for r in g.itertuples() if r.h2h]
        if h2h:
            lines += ["", "<details><summary>Head-to-head (last 5, for reading; not used by the model)"
                      "</summary>", ""] + h2h + ["", "</details>"]
        lines += [""]
    lines += ["---", "Data: football-data.co.uk, OpenLigaDB, Wikipedia (CC BY-SA) for cup and European dates.",
              "Rest = days since each team's last Match in any Competition we track; '?' = unknown."]
    text = "\n".join(lines)
    stem = config.REPORTS / f"brief_{today:%Y-%m-%d}"
    stem.with_suffix(".md").write_text(text, encoding="utf-8")
    preds.to_csv(stem.with_suffix(".csv"), index=False)
    return text


def highlights_text(preds: pd.DataFrame, today: date | None = None) -> str:
    """Short text for Telegram: Premier League, Favourite team, top value picks."""
    today = today or date.today()
    out = [f"⚽ Football brief {today:%a %d %b}"]
    sel = preds[preds["division"].isin(config.HIGHLIGHT_DIVISIONS) | preds.apply(is_favourite, axis=1)] \
        if len(preds) else preds
    for r in sel.itertuples():
        star = "⭐ " if is_favourite(r) else ""
        out.append(f"{star}{r.home} v {r.away}: {_pct(r.p_home)}/{_pct(r.p_draw)}/{_pct(r.p_away)}, "
                   f"likely {r.top_scores.split(',')[0]}, O2.5 {_pct(r.p_over25)}")
    vp = value_picks(preds, 5)
    if len(vp):
        out.append("Paper value picks:")
        out += [f"• {r.match} — {r.pick} @ {r.odds:.2f} (edge {r.edge:+.0%})" for r in vp.itertuples()]
    p = predict.paper_summary()
    out.append(f"Paper: {p.get('settled', 0)} settled, {p.get('profit', 0):+.1f}u")
    return "\n".join(out)
