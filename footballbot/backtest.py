"""Walk-forward backtest. For each Division, each week from 2017/18 on: fit on
the previous HISTORY_DAYS only, predict that week's Matches, then score them.

Writes data/backtest_predictions.csv and reports/backtest.md.
"""
from __future__ import annotations

import multiprocessing as mp
from datetime import date

import numpy as np
import pandas as pd

from . import benchmarks as bm
from . import config, ingest, model, wiki
from .freshness import add_freshness, build_schedule

TEST_FROM_SEASON = config.FIRST_SEASON + 2  # two seasons of warm-up


def _prepare() -> pd.DataFrame:
    with ingest.connect() as con:
        matches = pd.read_sql("select * from matches", con)
        fixtures = pd.read_sql("select * from fixtures", con)
    other = wiki.load_other_matches()
    sched = build_schedule(matches, fixtures, other)
    return add_freshness(matches, sched)


def _run_division(args) -> pd.DataFrame:
    code, df = args
    df = df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(df["date"])
    y = bm.outcome_index(df["hg"], df["ag"])

    # Elo, recorded before each Match
    elo = bm.Elo()
    elo_d = np.empty(len(df))
    for i, r in enumerate(df.itertuples()):
        elo_d[i] = elo.diff(r.home, r.away)
        elo.update(r.home, r.away, r.hg, r.ag)

    test = df.index[df["season"] >= TEST_FROM_SEASON]
    if not len(test):
        return pd.DataFrame()
    week = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.normalize()
    rows = []
    season_fits: dict[int, tuple] = {}
    for wk, idx in pd.Series(test, index=test).groupby(week[test]):
        idx = idx.to_numpy()
        as_of = pd.Timestamp(wk)
        trn_mask = (dates < as_of) & (dates >= as_of - pd.Timedelta(days=config.HISTORY_DAYS))
        train = df[trn_mask]
        season = int(df.loc[idx[0], "season"])
        if season not in season_fits:
            prior = (dates < as_of).to_numpy()
            eo = bm.EloOutcome().fit(elo_d[prior][-1500:], y[prior][-1500:])
            season_fits[season] = (eo, bm.base_rates(y[prior][-1500:]))
        eo, base = season_fits[season]
        fitted = {name: model.fit(train, as_of, **kw) for name, kw in config.MODEL_VARIANTS.items()}
        if any(v is None for v in fitted.values()):
            continue
        P_elo = eo.predict(elo_d[idx])
        for j, i in enumerate(idx):
            r = df.loc[i]
            row = {"match_id": r["match_id"], "division": code, "season": season,
                   "date": r["date"], "y": int(y[i]), "goals": int(r["hg"] + r["ag"]),
                   "elo_h": P_elo[j, 0], "elo_d": P_elo[j, 1], "elo_a": P_elo[j, 2],
                   "base_h": base[0], "base_d": base[1], "base_a": base[2],
                   "short_h": r["short_h"], "short_a": r["short_a"]}
            for c in ("odds_h", "odds_d", "odds_a", "odds_o25", "odds_u25",
                      "close_h", "close_d", "close_a", "close_o25", "close_u25"):
                row[c] = r[c]
            for name, m in fitted.items():
                p = model.predict_match(m, r["home"], r["away"],
                                        short_h=r["short_h"], short_a=r["short_a"])
                row[f"{name}|h"], row[f"{name}|d"], row[f"{name}|a"] = p["p_home"], p["p_draw"], p["p_away"]
                row[f"{name}|o25"] = p["p_over25"]
            rows.append(row)
    return pd.DataFrame(rows)


def run(processes: int | None = None, divisions: list[str] | None = None, log=print) -> pd.DataFrame:
    df = _prepare()
    groups = [(c, g) for c, g in df.groupby("division") if not divisions or c in divisions]
    log(f"backtest: {len(groups)} Divisions, {len(config.MODEL_VARIANTS)} variants ...")
    with mp.Pool(processes or max(1, mp.cpu_count() - 1)) as pool:
        parts = []
        for part in pool.imap_unordered(_run_division, groups):
            if len(part):
                log(f"  {part['division'].iloc[0]}: {len(part):,} test Matches")
            parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(config.DATA / "backtest_predictions.csv", index=False)
    report(out, log=log)
    return out


# --- scoring ------------------------------------------------------------------
def _probs(df: pd.DataFrame, prefix: str, sep: str = "|") -> np.ndarray:
    return df[[f"{prefix}{sep}h", f"{prefix}{sep}d", f"{prefix}{sep}a"]].to_numpy(float)


def _paper(df: pd.DataFrame, variant: str) -> dict:
    """Paper bet rule: one bet per market per Match where Edge >= threshold."""
    pre = df[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
    clo = df[["close_h", "close_d", "close_a"]].to_numpy(float)
    odds = np.where(np.isnan(pre), clo, pre)
    P = _probs(df, variant)
    edge = P * odds - 1
    edge = np.where(np.isnan(edge), -np.inf, edge)
    pick = edge.argmax(1)
    e = edge[np.arange(len(df)), pick]
    bet = e >= config.EDGE_THRESHOLD
    won = pick == df["y"].to_numpy()
    o = odds[np.arange(len(df)), pick]
    profit_1x2 = np.where(won, o - 1, -1)[bet]

    preou = df[["odds_o25", "odds_u25"]].to_numpy(float)
    clou = df[["close_o25", "close_u25"]].to_numpy(float)
    oddsou = np.where(np.isnan(preou), clou, preou)
    po = df[f"{variant}|o25"].to_numpy(float)
    Pou = np.column_stack([po, 1 - po])
    eou = np.where(np.isnan(oddsou), -np.inf, Pou * oddsou - 1)
    pk = eou.argmax(1)
    ee = eou[np.arange(len(df)), pk]
    betou = ee >= config.EDGE_THRESHOLD
    over = df["goals"].to_numpy() >= 3
    wonou = np.where(pk == 0, over, ~over)
    oo = oddsou[np.arange(len(df)), pk]
    profit_ou = np.where(wonou, oo - 1, -1)[betou]

    allp = np.concatenate([profit_1x2, profit_ou])
    alle = np.concatenate([e[bet], ee[betou]])
    bands = {}
    for lo, hi in ((0.05, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, np.inf)):
        sel = (alle >= lo) & (alle < hi)
        bands[f"roi_edge_{int(lo * 100)}-{'' if hi == np.inf else int(hi * 100)}%"] = \
            float(allp[sel].mean()) if sel.any() else np.nan
    # null: back every outcome at the same odds (= minus the bookmaker margin)
    valid = ~np.isnan(odds).any(1)
    Y = np.eye(3)[df["y"].to_numpy()][valid]
    null_roi = float(np.mean(Y * odds[valid] - 1)) if valid.any() else np.nan
    return {"bets": len(allp), "bets_1x2": len(profit_1x2), "bets_ou": len(profit_ou),
            "profit": float(allp.sum()), "roi": float(allp.mean()) if len(allp) else np.nan,
            "roi_1x2": float(profit_1x2.mean()) if len(profit_1x2) else np.nan,
            "roi_ou": float(profit_ou.mean()) if len(profit_ou) else np.nan,
            "null_roi": null_roi, **bands}


def score_table(df: pd.DataFrame) -> pd.DataFrame:
    y = df["y"].to_numpy()
    yo = (df["goals"].to_numpy() >= 3).astype(float)
    rows = []
    cands = {v: _probs(df, v) for v in config.MODEL_VARIANTS}
    cands["Elo"] = _probs(df, "elo", "_")
    cands["Base rates"] = _probs(df, "base", "_")
    has_close = ~df[["close_h", "close_d", "close_a"]].isna().any(axis=1).to_numpy()
    close = np.full((len(df), 3), np.nan)
    close[has_close] = bm.devig(df.loc[has_close, ["close_h", "close_d", "close_a"]].to_numpy(float))
    for name, P in cands.items():
        r = {"forecaster": name,
             "log_loss": bm.log_loss(P, y), "brier": bm.brier(P, y), "rps": bm.rps(P, y),
             "rps_vs_close_sample": bm.rps(P[has_close], y[has_close]) if has_close.any() else np.nan}
        if name in config.MODEL_VARIANTS:
            r["ou_log_loss"] = bm.binary_log_loss(df[f"{name}|o25"].to_numpy(float), yo)
        rows.append(r)
    if has_close.any():
        rows.append({"forecaster": "Closing odds (margin removed)",
                     "log_loss": bm.log_loss(close[has_close], y[has_close]),
                     "brier": bm.brier(close[has_close], y[has_close]),
                     "rps": np.nan,
                     "rps_vs_close_sample": bm.rps(close[has_close], y[has_close])})
    return pd.DataFrame(rows)


def calibration(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    P = _probs(df, variant).ravel()
    Y = np.eye(3)[df["y"].to_numpy()].ravel()
    bins = pd.cut(P, np.linspace(0, 1, 11))
    t = pd.DataFrame({"bin": bins, "p": P, "y": Y}).groupby("bin", observed=True)
    return t.agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


def report(df: pd.DataFrame, log=print) -> str:
    config.REPORTS.mkdir(exist_ok=True)
    overall = score_table(df)
    best = overall[overall["forecaster"].isin(config.MODEL_VARIANTS)].sort_values("rps").iloc[0]["forecaster"]
    lines = [f"# Backtest report ({date.today():%Y-%m-%d})", "",
             f"Walk-forward, weekly refits, test seasons {TEST_FROM_SEASON}/{(TEST_FROM_SEASON + 1) % 100:02d} "
             f"onward, {len(df):,} Matches in {df['division'].nunique()} Divisions.",
             "Lower is better for every score. `rps_vs_close_sample` = RPS on only the Matches that "
             "have Closing odds, so it is the fair comparison with the market.", "",
             "## All Divisions", "", overall.round(4).to_markdown(index=False), "",
             f"Best model variant by RPS: **{best}**.", "",
             "## Paper bets (Edge >= {:.0%}, flat 1 unit; pre-match average odds, or closing odds where no "
             "pre-match odds exist)".format(config.EDGE_THRESHOLD), ""]
    pb = pd.DataFrame([{"variant": v, **_paper(df, v)} for v in config.MODEL_VARIANTS])
    lines += [pb.round(4).to_markdown(index=False), "",
              "`null_roi` = backing every outcome at the same odds, i.e. the bookmaker margin. "
              "A real Edge shows up as ROI clearly above zero, not just above the null.", ""]

    lines += ["## By Division (best variant)", ""]
    per = []
    for code, g in df.groupby("division"):
        t = score_table(g).set_index("forecaster")
        p = _paper(g, best)
        per.append({"division": code, "matches": len(g),
                    "model_rps": t.loc[best, "rps_vs_close_sample"],
                    "elo_rps": t.loc["Elo", "rps_vs_close_sample"],
                    "close_rps": t.loc["Closing odds (margin removed)", "rps_vs_close_sample"]
                    if "Closing odds (margin removed)" in t.index else np.nan,
                    "bets": p["bets"], "roi": p["roi"]})
    lines += [pd.DataFrame(per).round(4).to_markdown(index=False), ""]

    lines += ["## By season (best variant)", ""]
    per = []
    for s, g in df.groupby("season"):
        t = score_table(g).set_index("forecaster")
        p = _paper(g, best)
        per.append({"season": f"{s}/{(s + 1) % 100:02d}", "matches": len(g),
                    "model_rps": t.loc[best, "rps_vs_close_sample"],
                    "close_rps": t.loc["Closing odds (margin removed)", "rps_vs_close_sample"]
                    if "Closing odds (margin removed)" in t.index else np.nan,
                    "bets": p["bets"], "roi": p["roi"]})
    lines += [pd.DataFrame(per).round(4).to_markdown(index=False), ""]

    lines += [f"## Calibration ({best}, all 1X2 outcomes)", "",
              calibration(df, best).round(3).to_markdown(index=False), ""]
    short = df[(df["short_h"] == 1) | (df["short_a"] == 1)]
    lines += ["## Freshness sample", "",
              f"{len(short):,} test Matches ({len(short) / len(df):.1%}) had at least one team on "
              f"<= {config.SHORT_REST_DAYS} days' rest.", ""]
    text = "\n".join(lines)
    (config.REPORTS / "backtest.md").write_text(text, encoding="utf-8")
    log(f"report: {config.REPORTS / 'backtest.md'}")
    return text
