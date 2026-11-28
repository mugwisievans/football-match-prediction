"""Benchmarks the model must beat: base rates, Elo, and bookmaker odds
(margin removed), plus the scoring rules."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-12


# --- scoring rules -------------------------------------------------------------
def outcome_index(hg, ag) -> np.ndarray:
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def log_loss(P: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], EPS, 1))))


def brier(P: np.ndarray, y: np.ndarray) -> float:
    Y = np.eye(P.shape[1])[y]
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def rps(P: np.ndarray, y: np.ndarray) -> float:
    Y = np.eye(3)[y]
    cp, cy = np.cumsum(P, 1)[:, :2], np.cumsum(Y, 1)[:, :2]
    return float(np.mean(np.sum((cp - cy) ** 2, axis=1) / 2))


def binary_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# --- odds ------------------------------------------------------------------------
def devig(odds: np.ndarray) -> np.ndarray:
    """Proportional margin removal. odds: (n, k) decimal odds."""
    inv = 1.0 / odds
    return inv / inv.sum(axis=1, keepdims=True)


# --- Elo -------------------------------------------------------------------------
class Elo:
    def __init__(self, k: float = 20.0, home_adv: float = 60.0):
        self.k, self.hfa = k, home_adv
        self.r: dict[str, float] = {}

    def diff(self, home: str, away: str) -> float:
        return self.r.get(home, 1450.0) - self.r.get(away, 1450.0) + self.hfa

    def update(self, home: str, away: str, hg: int, ag: int) -> None:
        d = self.diff(home, away)
        e = 1 / (1 + 10 ** (-d / 400))
        s = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        gd = abs(hg - ag)
        mult = 1 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
        delta = self.k * mult * (s - e)
        self.r[home] = self.r.get(home, 1450.0) + delta
        self.r[away] = self.r.get(away, 1450.0) - delta


class EloOutcome:
    """Maps an Elo difference to H/D/A with an ordered-logit fitted on training data."""

    def __init__(self):
        self.c = np.array([-0.3, 0.3, 0.004])

    @staticmethod
    def _probs(c, d):
        lo, hi, s = c
        p_away = 1 / (1 + np.exp(-(lo - s * d)))
        p_not_home = 1 / (1 + np.exp(-(hi - s * d)))
        return np.column_stack([1 - p_not_home, p_not_home - p_away, p_away])

    def fit(self, d: np.ndarray, y: np.ndarray) -> "EloOutcome":
        if len(d) < 100:
            return self

        def nll(c):
            if c[1] <= c[0]:
                return 1e9
            P = self._probs(c, d)
            return -np.sum(np.log(np.clip(P[np.arange(len(y)), y], EPS, 1)))

        self.c = minimize(nll, self.c, method="Nelder-Mead").x
        return self

    def predict(self, d: np.ndarray) -> np.ndarray:
        return np.clip(self._probs(self.c, np.atleast_1d(d)), EPS, 1)


def base_rates(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=3) / max(len(y), 1)
