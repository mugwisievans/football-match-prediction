"""Static configuration: Covered divisions, seasons, paths, model settings."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
DB_PATH = DATA / "football.sqlite"
REPORTS = ROOT / "reports"
TEAMNEWS_PATH = ROOT / "teamnews.csv"
ALIASES_PATH = ROOT / "aliases.csv"

USER_AGENT = "FootballPredictionBot/0.1 (personal non-commercial research; python-requests)"

FIRST_SEASON = 2015  # 2015/16
CURRENT_SEASON = 2026  # 2026/27 (season named by its starting year)


@dataclass(frozen=True)
class Division:
    code: str  # our code (football-data.co.uk code where one exists)
    name: str
    country: str  # football-data.co.uk country name / ISO-ish key used for aliasing
    source: str  # "main" | "extra" | "openliga"
    tier: str = "B"
    paper_bets: bool = True
    calendar_year: bool = False  # extra leagues that run spring-autumn


DIVISIONS: list[Division] = [
    Division("E0", "England Premier League", "England", "main"),
    Division("E1", "England Championship", "England", "main"),
    Division("E2", "England League One", "England", "main"),
    Division("E3", "England League Two", "England", "main"),
    Division("EC", "England National League", "England", "main"),
    Division("SC0", "Scotland Premiership", "Scotland", "main"),
    Division("SC1", "Scotland Championship", "Scotland", "main"),
    Division("SC2", "Scotland League One", "Scotland", "main"),
    Division("SC3", "Scotland League Two", "Scotland", "main"),
    Division("D1", "Germany Bundesliga", "Germany", "main"),
    Division("D2", "Germany 2. Bundesliga", "Germany", "main"),
    Division("D3", "Germany 3. Liga", "Germany", "openliga", paper_bets=False),
    Division("I1", "Italy Serie A", "Italy", "main"),
    Division("I2", "Italy Serie B", "Italy", "main"),
    Division("SP1", "Spain La Liga", "Spain", "main"),
    Division("SP2", "Spain Segunda", "Spain", "main"),
    Division("F1", "France Ligue 1", "France", "main"),
    Division("F2", "France Ligue 2", "France", "main"),
    Division("N1", "Netherlands Eredivisie", "Netherlands", "main"),
    Division("B1", "Belgium Pro League", "Belgium", "main"),
    Division("P1", "Portugal Primeira Liga", "Portugal", "main"),
    Division("T1", "Turkey Super Lig", "Turkey", "main"),
    Division("G1", "Greece Super League", "Greece", "main"),
    Division("AUT", "Austria Bundesliga", "Austria", "extra"),
    Division("DNK", "Denmark Superliga", "Denmark", "extra"),
    Division("FIN", "Finland Veikkausliiga", "Finland", "extra", calendar_year=True),
    Division("IRL", "Ireland Premier Division", "Ireland", "extra", calendar_year=True),
    Division("NOR", "Norway Eliteserien", "Norway", "extra", calendar_year=True),
    Division("POL", "Poland Ekstraklasa", "Poland", "extra"),
    Division("ROU", "Romania Liga I", "Romania", "extra"),
    Division("SWE", "Sweden Allsvenskan", "Sweden", "extra", calendar_year=True),
    Division("SWZ", "Switzerland Super League", "Switzerland", "extra"),
]
DIV_BY_CODE = {d.code: d for d in DIVISIONS}

FAVOURITE_TEAMS = ["Barcelona"]
HIGHLIGHT_DIVISIONS = ["E0"]

# --- model -------------------------------------------------------------------
HISTORY_DAYS = 3 * 365  # training window
XI_PER_DAY = 0.0019  # time decay (~ Dixon-Coles 0.0065 per half-week)
MAX_GOALS = 10
SHORT_REST_DAYS = 3  # a team on <= this many days' rest counts as short-rested
CONGESTION_WINDOW = 14
MIN_TRAIN_MATCHES = 150

# Variants compared by the backtest. "default" is what predict uses.
MODEL_VARIANTS = {
    "goals": dict(shots_weight=0.0, freshness=False),
    "goals+shots": dict(shots_weight=0.4, freshness=False),
    "goals+freshness": dict(shots_weight=0.0, freshness=True),
    "goals+shots+freshness": dict(shots_weight=0.4, freshness=True),
}
DEFAULT_VARIANT = "goals+shots"  # chosen by the 2026-11-13 backtest (best RPS); Freshness did not help

# --- paper bets --------------------------------------------------------------
EDGE_THRESHOLD = 0.05
STAKE = 1.0

# --- manual team news multipliers (user judgement, not evidence-based) --------
TEAMNEWS_IMPACT = {
    # importance -> (own attack multiplier, own defence multiplier: goals conceded)
    ("attack", "star"): (0.88, 1.00),
    ("attack", "regular"): (0.95, 1.00),
    ("defence", "star"): (1.00, 1.10),
    ("defence", "regular"): (1.00, 1.04),
    ("keeper", "star"): (1.00, 1.10),
    ("keeper", "regular"): (1.00, 1.04),
    ("midfield", "star"): (0.94, 1.05),
    ("midfield", "regular"): (0.97, 1.02),
}
