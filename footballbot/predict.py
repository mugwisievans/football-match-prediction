"""Daily Predictions, Paper bets and settlement."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import config, ingest, model, teamnews, wiki
from .freshness import add_freshness, build_schedule

PRED_COLS = ["match_id", "run_date", "division", "date", "time", "home", "away", "tier", "variant",
             "p_home", "p_draw", "p_away", "p_over25", "p_under25", "p_btts", "exp_home", "exp_away",
             "top_scores", "rest_h", "rest_a", "cong_h", "cong_a", "news",
             "odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25",
             "edge_h", "edge_d", "edge_a", "edge_o25", "edge_u25", "form_h", "form_a", "h2h"]


def _load():
    with ingest.connect() as con:
        matches = pd.read_sql("select * from matches", con)
        fixtures = pd.read_sql("select * from fixtures", con)
    return matches, fixtures


def _form(matches: pd.DataFrame, team: str, n: int = 5) -> str:
    m = matches[(matches["home"] == team) | (matches["away"] == team)].tail(n)
    out = []
    for r in m.itertuples():
        gf, ga = (r.hg, r.ag) if r.home == team else (r.ag, r.hg)
        out.append("W" if gf > ga else "D" if gf == ga else "L")
    return "".join(out)


def _h2h(matches: pd.DataFrame, home: str, away: str, n: int = 5) -> str:
    m = matches[((matches["home"] == home) & (matches["away"] == away))
                | ((matches["home"] == away) & (matches["away"] == home))].tail(n)
    return "; ".join(f"{r.date[:4]} {r.home} {r.hg}-{r.ag} {r.away}" for r in m.itertuples())


def predict(days: int = 2, today: date | None = None, log=print) -> pd.DataFrame:
    today = today or date.today()
    start, end = today.isoformat(), (today + timedelta(days=days)).isoformat()
    matches, fixtures = _load()
    if not len(fixtures):
        log("predict: no Fixtures in the database. Run `fetch` first.")
        return pd.DataFrame()
    fx = fixtures[(fixtures["date"] >= start) & (fixtures["date"] <= end)].copy()
    sched = build_schedule(matches, fixtures, wiki.load_other_matches())
    fx = add_freshness(fx, sched)
    variant = config.MODEL_VARIANTS[config.DEFAULT_VARIANT]
    if variant.get("freshness"):
        matches = add_freshness(matches, sched)
    as_of = pd.Timestamp(today)
    rows = []
    for code, g in fx.groupby("division"):
        hist = matches[(matches["division"] == code)
                       & (pd.to_datetime(matches["date"]) >= as_of - pd.Timedelta(days=config.HISTORY_DAYS))
                       & (matches["date"] < start)]
        m = model.fit(hist, as_of, **variant)
        if m is None:
            log(f"  {code}: not enough history, skipped")
            continue
        div_all = matches[matches["division"] == code]
        for r in g.itertuples():
            mh, nh = teamnews.multipliers(r.home, r.date)
            ma, na = teamnews.multipliers(r.away, r.date)
            p = model.predict_match(m, r.home, r.away, short_h=r.short_h, short_a=r.short_a,
                                    mult_h=mh, mult_a=ma)
            row = {"match_id": r.match_id, "run_date": start, "division": code, "date": r.date,
                   "time": r.time, "home": r.home, "away": r.away,
                   "tier": config.DIV_BY_CODE[code].tier, "variant": config.DEFAULT_VARIANT, **p,
                   "rest_h": r.rest_h, "rest_a": r.rest_a, "cong_h": r.cong_h, "cong_a": r.cong_a,
                   "news": "; ".join(nh + na),
                   "form_h": _form(div_all, r.home), "form_a": _form(div_all, r.away),
                   "h2h": _h2h(div_all, r.home, r.away)}
            for k in ("odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25"):
                row[k] = getattr(r, k, np.nan)
            for k, pk in (("h", "p_home"), ("d", "p_draw"), ("a", "p_away"),
                          ("o25", "p_over25"), ("u25", "p_under25")):
                o = row[f"odds_{k}"]
                row[f"edge_{k}"] = p[pk] * o - 1 if pd.notna(o) and o > 1 else np.nan
            rows.append(row)
    preds = pd.DataFrame(rows, columns=PRED_COLS)
    if len(preds):
        _store(preds)
        _place_paper_bets(preds)
    log(f"predict: {len(preds)} Predictions for {start} to {end}")
    return preds


def _store(preds: pd.DataFrame) -> None:
    with ingest.connect() as con:
        try:
            old = pd.read_sql("select * from predictions", con)
            old = old[~(old["match_id"].isin(preds["match_id"]) & (old["run_date"] == preds["run_date"].iloc[0]))]
            allp = pd.concat([old, preds], ignore_index=True)
        except Exception:
            allp = preds
        allp.to_sql("predictions", con, if_exists="replace", index=False)


def _place_paper_bets(preds: pd.DataFrame) -> None:
    """One Paper bet per market per Fixture: the first run that finds Edge places it."""
    bets = []
    for r in preds.itertuples():
        if not config.DIV_BY_CODE[r.division].paper_bets:
            continue
        for market, sels in (("1X2", ("h", "d", "a")), ("OU2.5", ("o25", "u25"))):
            edges = {s: getattr(r, f"edge_{s}") for s in sels}
            edges = {s: e for s, e in edges.items() if pd.notna(e)}
            if not edges:
                continue
            s = max(edges, key=edges.get)
            if edges[s] >= config.EDGE_THRESHOLD:
                prob = {"h": r.p_home, "d": r.p_draw, "a": r.p_away,
                        "o25": r.p_over25, "u25": r.p_under25}[s]
                bets.append({"match_id": r.match_id, "market": market, "selection": s,
                             "division": r.division, "date": r.date, "home": r.home, "away": r.away,
                             "prob": prob, "odds": getattr(r, f"odds_{s}"), "edge": edges[s],
                             "stake": config.STAKE, "placed": datetime.now().isoformat(timespec="minutes"),
                             "result": "", "profit": np.nan})
    if not bets:
        return
    new = pd.DataFrame(bets)
    with ingest.connect() as con:
        try:
            old = pd.read_sql("select * from paper_bets", con)
            key = old["match_id"] + "|" + old["market"]
            new = new[~(new["match_id"] + "|" + new["market"]).isin(key)]
            allb = pd.concat([old, new], ignore_index=True)
        except Exception:
            allb = new
        allb.to_sql("paper_bets", con, if_exists="replace", index=False)


def settle(log=print) -> pd.DataFrame:
    with ingest.connect() as con:
        try:
            bets = pd.read_sql("select * from paper_bets", con)
        except Exception:
            log("settle: no Paper bets yet")
            return pd.DataFrame()
        res = pd.read_sql("select match_id, hg, ag from matches", con)
    bets = bets.drop(columns=[c for c in ("hg", "ag") if c in bets]).merge(res, on="match_id", how="left")
    open_ = (bets["result"] == "") | bets["result"].isna()
    done = open_ & bets["hg"].notna()
    for i in bets.index[done]:
        hg, ag, s = bets.at[i, "hg"], bets.at[i, "ag"], bets.at[i, "selection"]
        won = {"h": hg > ag, "d": hg == ag, "a": hg < ag,
               "o25": hg + ag >= 3, "u25": hg + ag <= 2}[s]
        bets.at[i, "result"] = "won" if won else "lost"
        bets.at[i, "profit"] = (bets.at[i, "odds"] - 1) * bets.at[i, "stake"] if won else -bets.at[i, "stake"]
    bets = bets.drop(columns=["hg", "ag"])
    with ingest.connect() as con:
        bets.to_sql("paper_bets", con, if_exists="replace", index=False)
    log(f"settle: {int(done.sum())} Paper bets settled; {int((bets['result'] == '').sum())} open")
    return bets


def paper_summary() -> dict:
    with ingest.connect() as con:
        try:
            b = pd.read_sql("select * from paper_bets", con)
        except Exception:
            return {"bets": 0, "settled": 0, "profit": 0.0, "roi": np.nan, "open": 0}
    s = b[b["result"].isin(["won", "lost"])]
    return {"bets": len(b), "settled": len(s), "won": int((s["result"] == "won").sum()),
            "profit": float(s["profit"].sum()), "roi": float(s["profit"].sum() / s["stake"].sum()) if len(s) else np.nan,
            "open": int((b["result"] == "").sum())}
