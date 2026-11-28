from datetime import date

import numpy as np
import pandas as pd
import pytest

from footballbot import aliases, benchmarks as bm, config, freshness, ingest, model, teamnews, wiki


# --- model ------------------------------------------------------------------------
def _league(n_rounds=12, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    strength = {t: 0.4 - 0.08 * i for i, t in enumerate(teams)}
    rows, d = [], pd.Timestamp("2024-08-01")
    for k in range(n_rounds):
        for i, h in enumerate(teams):
            for a in teams[i + 1:]:
                if rng.random() < 0.5:
                    h, a = a, h
                lam = np.exp(0.15 + 0.25 + strength[h] - strength[a])
                mu = np.exp(0.15 + strength[a] - strength[h])
                rows.append({"date": d.strftime("%Y-%m-%d"), "home": h, "away": a,
                             "hg": rng.poisson(lam), "ag": rng.poisson(mu),
                             "hst": np.nan, "ast": np.nan, "short_h": 0.0, "short_a": 0.0})
        d += pd.Timedelta(days=7)
    return pd.DataFrame(rows), d


def test_score_matrix_is_a_distribution():
    M = model.score_matrix(1.6, 1.1, -0.05)
    assert M.shape == (11, 11)
    assert M.sum() == pytest.approx(1.0)
    mk = model.markets(M)
    assert mk["p_home"] + mk["p_draw"] + mk["p_away"] == pytest.approx(1.0)
    assert mk["p_over25"] + mk["p_under25"] == pytest.approx(1.0)
    assert mk["p_home"] > mk["p_away"]


def test_fit_ranks_stronger_team_higher():
    df, as_of = _league()
    m = model.fit(df, as_of)
    assert m is not None
    assert m.home > 0
    p = model.predict_match(m, "T0", "T9")
    q = model.predict_match(m, "T9", "T0")
    assert p["p_home"] > 0.6 > q["p_home"]


def test_fit_with_freshness_and_shots_runs():
    df, as_of = _league()
    df["hst"], df["ast"] = df["hg"] * 3 + 1, df["ag"] * 3 + 1
    df.loc[::5, "short_h"] = 1.0
    m = model.fit(df, as_of, shots_weight=0.4, freshness=True)
    assert m.freshness and np.isfinite(m.b_own)


def test_unseen_team_is_below_average():
    df, as_of = _league()
    m = model.fit(df, as_of)
    p = model.predict_match(m, "T4", "Newcomers")
    assert p["p_home"] > p["p_away"]


def test_team_news_lowers_attack():
    df, as_of = _league()
    m = model.fit(df, as_of)
    base = model.predict_match(m, "T0", "T5")
    hurt = model.predict_match(m, "T0", "T5", mult_h=(0.88, 1.0))
    assert hurt["exp_home"] == pytest.approx(base["exp_home"] * 0.88)
    assert hurt["p_home"] < base["p_home"]


# --- benchmarks -------------------------------------------------------------------
def test_devig_and_scores():
    P = bm.devig(np.array([[2.0, 3.5, 4.0]]))
    assert P.sum() == pytest.approx(1.0)
    y = np.array([0])
    assert bm.rps(np.array([[1.0, 0, 0]]), y) == 0
    assert bm.rps(np.array([[0, 0, 1.0]]), y) == pytest.approx(1.0)
    assert bm.brier(np.array([[1.0, 0, 0]]), y) == 0


def test_elo_outcome_probabilities_sum_to_one():
    P = bm.EloOutcome().predict(np.array([-200.0, 0.0, 200.0]))
    assert np.allclose(P.sum(1), 1)
    assert P[2, 0] > P[0, 0]


# --- freshness --------------------------------------------------------------------
def test_rest_days_and_congestion():
    m = pd.DataFrame({"division": ["E0", "E0"], "date": ["2026-10-01", "2026-10-08"],
                      "home": ["Arsenal", "Chelsea"], "away": ["Chelsea", "Arsenal"]})
    other = pd.DataFrame({"key": ["England|Arsenal"], "date": ["2026-10-05"]})
    s = freshness.build_schedule(m, None, other)
    out = freshness.add_freshness(m, s)
    # second Match: Arsenal (away) played a cup game on the 5th -> 3 days' rest
    assert out.loc[1, "rest_a"] == 3
    assert out.loc[1, "short_a"] == 1
    assert out.loc[1, "rest_h"] == 7
    assert out.loc[1, "cong_a"] == 2
    assert np.isnan(out.loc[0, "rest_h"])


# --- aliases ----------------------------------------------------------------------
@pytest.mark.parametrize("wiki_name,ours", [
    ("Manchester United F.C.", "Man United"),
    ("Nottingham Forest F.C.", "Nott'm Forest"),
    ("Borussia Mönchengladbach", "M'gladbach"),
    ("Atlético Madrid", "Ath Madrid"),
    ("FC Barcelona", "Barcelona"),
    ("Paris Saint-Germain F.C.", "Paris SG"),
])
def test_similarity_matches_abbreviations(wiki_name, ours):
    assert aliases.similarity(wiki_name, ours) >= aliases.THRESHOLD


def test_similarity_keeps_manchester_clubs_apart():
    assert aliases.similarity("Manchester City F.C.", "Man United") < aliases.THRESHOLD


# --- wikipedia parsing ------------------------------------------------------------
BOX = """{{Football box
|date       = {{Start date|2016|9|13|df=y}}
|time       = 20:45
|team1      = [[Paris Saint-Germain FC|Paris Saint-Germain]] {{fbaicon|FRA|1974}}
|score      = 1–1
|team2      = {{fbaicon|ENG}} [[Arsenal F.C.|Arsenal]]
|goals1     =
*[[Edinson Cavani|Cavani]] {{goal|1}}
|stadium    = [[Parc des Princes]], [[Paris]]
}}
text
{{#invoke:Football box|main
|date = 1 August 2026
|team1 = [[Tranmere Rovers F.C.|Tranmere Rovers]] (4)
|score = 2–0
|team2 = [[Bolton Wanderers F.C.|Bolton]] (3)
}}"""


def test_parse_football_boxes():
    rows = wiki.parse_page(BOX, "UCL", None)
    assert len(rows) == 2
    assert rows[0]["date"] == "2016-09-13"
    assert rows[0]["team1_title"] == "Paris Saint-Germain FC" and rows[0]["country1"] == "France"
    assert rows[0]["team2_title"] == "Arsenal F.C." and rows[0]["country2"] == "England"
    rows = wiki.parse_page(BOX, "EFL Cup", "England")
    assert rows[1]["date"] == "2026-08-01"
    assert rows[1]["team2"] == "Bolton" and rows[1]["country2"] == "England"


@pytest.mark.parametrize("s,expected", [
    ("{{Start date|2016|9|13|df=y}}", "2016-09-13"),
    ("{{start date|df=yes|2020|1|5}}", "2020-01-05"),
    ("[[1 August]] 2026", "2026-08-01"),
    ("1 August 2026", "2026-08-01"),
    ("August 1, 2026", "2026-08-01"),
])
def test_parse_date(s, expected):
    assert wiki.parse_date(s) == expected


# --- ingest -----------------------------------------------------------------------
def test_parse_main_handles_old_and_new_headers(tmp_path):
    old = tmp_path / "old.csv"
    old.write_text("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HST,AST,BbAvH,BbAvD,BbAvA,BbAv>2.5,BbAv<2.5,PSCH,PSCD,PSCA\n"
                   "E0,08/08/15,Bournemouth,Aston Villa,0,1,A,2,3,2.0,3.4,3.9,1.9,1.9,1.95,3.6,4.2\n",
                   encoding="latin-1")
    new = tmp_path / "new.csv"
    new.write_text("﻿Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HxG,AxG,HST,AST,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5,AvgCH,AvgCD,AvgCA\n"
                   "E0,15/08/2026,15:00,Arsenal,Chelsea,2,2,D,1.5,1.1,6,4,2.1,3.5,3.4,1.7,2.1,2.0,3.6,3.5\n",
                   encoding="utf-8")
    a = ingest.parse_main(old, "E0", 2015).iloc[0]
    b = ingest.parse_main(new, "E0", 2026).iloc[0]
    assert a["date"] == "2015-08-08" and a["odds_h"] == 2.0 and a["close_h"] == 1.95
    assert b["date"] == "2026-08-15" and b["hxg"] == 1.5 and b["close_h"] == 2.0 and b["odds_o25"] == 1.7


# --- team news --------------------------------------------------------------------
def test_team_news_multipliers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TEAMNEWS_PATH", tmp_path / "tn.csv")
    teamnews.add("Barcelona", "Striker", "attack", "star", today=date(2026, 11, 13))
    teamnews.add("Barcelona", "Keeper", "keeper", "regular", today=date(2026, 11, 13))
    (att, conc), notes = teamnews.multipliers("barcelona", "2026-11-15")
    assert att == pytest.approx(0.88) and conc == pytest.approx(1.04)
    assert len(notes) == 2
    (att, _), _ = teamnews.multipliers("Barcelona", "2026-12-30")  # expired
    assert att == 1.0
    assert teamnews.clear("Barcelona", "Striker") == 1
