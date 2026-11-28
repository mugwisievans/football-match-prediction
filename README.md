# football-match-prediction

[![tests](https://github.com/mugwisievans/football-match-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/mugwisievans/football-match-prediction/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**A Dixon-Coles football model for 33 European divisions, tested honestly against the bookmakers' closing odds over 94,065 matches. Its finding: it doesn't beat them.**

> **Paper betting only. Not betting advice.** No real money is ever staked by this code.

![Backtest: model accuracy vs closing odds, and ROI by claimed edge](docs/backtest.png)

## The problem

Can a free, transparent statistical model find value in football betting markets? Most "prediction bots" answer by showing a handful of winning tips. This project tests the question properly: a walk-forward backtest over nine seasons, scored against simple baselines **and** against the market's own closing prices.

## What I built

- **Goals model**: one per division, refitted weekly. Time-weighted Poisson attack/defence/home ratings with the Dixon-Coles low-score correction. Produces 1X2, correct-score, over/under 2.5 and both-teams-to-score probabilities.
- **Variants** compared in the backtest: goals only, + shots on target, + **Freshness** (rest days and match load across league, cup and European games), and all three.
- **Benchmarks**: base rates, an Elo model, and closing odds with the bookmaker margin removed.
- **Paper betting**: flat 1-unit bets wherever the model's edge over the odds is ≥ 5%, settled from results.
- **Daily run**: ingest → settle paper bets → predict the next 48 h → write a matchday brief (Markdown + CSV), optionally pushed to Telegram.
- **Team news**: manual key-player absences scale a team's expected goals.

```
football-data.co.uk ─┐
OpenLigaDB ──────────┼─> ingest ─> SQLite ─> model (per division) ─> predictions ─> brief / paper bets
Wikipedia (cups) ────┘                          ▲
                              team news (manual) ┘
```

## Results

Walk-forward backtest, weekly refits, seasons 2017/18–2025/26, 94,065 matches in 32 divisions. Full tables: [reports/backtest.md](reports/backtest.md).

| Forecaster | Ranked probability score (lower is better)* |
|---|---|
| Base rates | 0.2291 |
| Elo | 0.2102 |
| Goals model | 0.2102 |
| **Goals + shots (best variant)** | **0.2095** |
| Closing odds, margin removed | **0.2031** |

\* On the matches that have closing odds, so the comparison with the market is fair.

- The model clearly beats naive base rates and edges out Elo. Shots on target help; Freshness doesn't.
- **The market is better in every division and every season that has closing odds.**
- Paper bets at ≥ 5% edge lost **−11.0% ROI** over 74,242 bets, worse than the −7.9% you'd lose by backing everything blindly (the bookmaker margin). The larger the claimed edge, the larger the loss: a sign that big "edges" are mostly model error.

**Takeaway:** a public-data goals model is a sound forecaster but no match for closing prices. The 5% edge rule should not be used with money.

## Stack

Python 3.11+, NumPy, SciPy (model fitting), pandas, SQLite, requests, pytest.

## Run it locally

```bash
git clone https://github.com/mugwisievans/football-match-prediction.git
cd football-match-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                   # runs on synthetic leagues, no download needed

python -m footballbot fetch              # download data (read "Data and terms" first)
python -m footballbot backtest           # ~10–20 min, writes reports/backtest.md
python -m footballbot run                # daily run: settle, predict next 48 h, write brief
```

| Command | What it does |
|---|---|
| `fetch` | Downloads football-data.co.uk, OpenLigaDB and Wikipedia, then rebuilds the database. Run by hand. `--no-wiki` skips Wikipedia. |
| `run` | Ingest, settle paper bets, predict the next 48 h, write `reports/brief_YYYY-MM-DD.md`. Add `--fetch` to download first. |
| `predict --days 3` | Predict only, over a custom window. |
| `backtest` | Walk-forward test against Elo, base rates and closing odds. |
| `out "Team" "Player" --role attack --importance star` | Record a key-player absence (7 days unless `--until YYYY-MM-DD`). |
| `back "Team" "Player"` / `news` | Remove an absence / list active team news. |
| `teams <text>` / `status` | Find a team's exact name / show database size and paper record. |

Telegram (optional): copy `secrets.example.toml` to `secrets.toml` and fill in your own bot token.

## Data and terms

No match data is included in this repository. `fetch` downloads it to `data/` on your machine.

- **football-data.co.uk**: results, shots and odds. Its terms limit use to private individuals and exclude automated bots and scrapers. Run `fetch` by hand, for personal use only, and check their current terms before you do.
- **OpenLigaDB**: ODbL.
- **Wikipedia**: CC BY-SA 4.0, used for cup and European fixture dates.

Team-name matching between sources uses [aliases.csv](aliases.csv). Vocabulary: [GLOSSARY.md](GLOSSARY.md).

## Status and limits

- v1, built November 2026. Paper only; it will stay that way unless a future version beats closing odds out of sample.
- Team-news impact sizes are judgement, not fitted: no free player-level data exists.
- xG columns only appear from 2026/27, so they aren't used yet.
- Ideas for next: model the market directly (e.g. predict closing-line movement from opening odds) rather than trying to out-forecast it.

## License

MIT, see [LICENSE](LICENSE).
