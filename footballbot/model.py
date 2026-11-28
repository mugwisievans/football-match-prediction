"""Goals model: time-weighted Poisson team ratings with a Dixon-Coles low-score
correction, optional shots blend and optional Freshness covariates.

log(rate of team t scoring vs opponent o) =
    mu + home*is_home + att[t] + dfn[o] + b_own*short_rest[t] + b_opp*short_rest[o]

Fitted per Division on the last HISTORY_DAYS of Matches, weighted by
exp(-XI_PER_DAY * age_days). Ratings get a small ridge penalty so teams with
few Matches shrink towards average.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

from . import config

RIDGE = 2.0
UNSEEN_ATT, UNSEEN_DEF = -0.12, 0.12  # newcomers (usually promoted) start below average


@dataclass
class FittedModel:
    teams: dict[str, int]
    mu: float
    home: float
    att: np.ndarray
    dfn: np.ndarray
    b_own: float = 0.0
    b_opp: float = 0.0
    rho: float = 0.0
    freshness: bool = False
    n_train: int = 0
    extras: dict = field(default_factory=dict)

    def _ad(self, team: str) -> tuple[float, float]:
        i = self.teams.get(team)
        if i is None:
            return UNSEEN_ATT, UNSEEN_DEF
        return float(self.att[i]), float(self.dfn[i])

    def rates(self, home: str, away: str, short_h: float = 0.0, short_a: float = 0.0,
              mult_h: tuple[float, float] = (1.0, 1.0),
              mult_a: tuple[float, float] = (1.0, 1.0)) -> tuple[float, float]:
        ah, dh = self._ad(home)
        aa, da = self._ad(away)
        fh = (self.b_own * short_h + self.b_opp * short_a) if self.freshness else 0.0
        fa = (self.b_own * short_a + self.b_opp * short_h) if self.freshness else 0.0
        lam = np.exp(self.mu + self.home + ah + da + fh)
        mu_ = np.exp(self.mu + aa + dh + fa)
        # team-news multipliers: (own attack, own goals conceded)
        lam *= mult_h[0] * mult_a[1]
        mu_ *= mult_a[0] * mult_h[1]
        return float(lam), float(mu_)


def _tau(x, y, lam, mu, rho):
    t = np.ones_like(lam, dtype=float)
    t = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lam * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + mu * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return t


def fit(train: pd.DataFrame, as_of: pd.Timestamp, *, shots_weight: float = 0.0,
        freshness: bool = False) -> FittedModel | None:
    """train: Matches strictly before as_of, with columns home, away, hg, ag, date,
    hst, ast and (if freshness) short_h, short_a."""
    if len(train) < config.MIN_TRAIN_MATCHES:
        return None
    teams = sorted(set(train["home"]) | set(train["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    h = train["home"].map(idx).to_numpy()
    a = train["away"].map(idx).to_numpy()
    age = (as_of - pd.to_datetime(train["date"])).dt.days.to_numpy()
    w = np.exp(-config.XI_PER_DAY * age)
    hg = train["hg"].to_numpy(float)
    ag = train["ag"].to_numpy(float)

    yh, ya = hg.copy(), ag.copy()
    if shots_weight > 0 and "hst" in train:
        hst = train["hst"].to_numpy(float)
        ast = train["ast"].to_numpy(float)
        ok = ~np.isnan(hst) & ~np.isnan(ast)
        if ok.sum() > 50:
            conv = (hg[ok].sum() + ag[ok].sum()) / max(hst[ok].sum() + ast[ok].sum(), 1)
            yh[ok] = (1 - shots_weight) * hg[ok] + shots_weight * conv * hst[ok]
            ya[ok] = (1 - shots_weight) * ag[ok] + shots_weight * conv * ast[ok]

    # stacked observations: home scoring, away scoring
    T = np.concatenate([h, a])
    O = np.concatenate([a, h])
    isH = np.concatenate([np.ones(len(h)), np.zeros(len(a))])
    Y = np.concatenate([yh, ya])
    W = np.concatenate([w, w])
    if freshness:
        sh = train["short_h"].to_numpy(float)
        sa = train["short_a"].to_numpy(float)
        own = np.concatenate([sh, sa])
        opp = np.concatenate([sa, sh])
    else:
        own = opp = np.zeros_like(Y)

    k = 2 + 2 * n + 2

    def f(p):
        mu, home = p[0], p[1]
        att, dfn = p[2:2 + n], p[2 + n:2 + 2 * n]
        bo, bp = p[-2], p[-1]
        eta = mu + home * isH + att[T] + dfn[O] + bo * own + bp * opp
        lam = np.exp(eta)
        nll = np.sum(W * (lam - Y * eta)) + 0.5 * RIDGE * (att @ att + dfn @ dfn)
        r = W * (lam - Y)
        g = np.empty(k)
        g[0] = r.sum()
        g[1] = (r * isH).sum()
        g[2:2 + n] = np.bincount(T, r, n) + RIDGE * att
        g[2 + n:2 + 2 * n] = np.bincount(O, r, n) + RIDGE * dfn
        g[-2] = (r * own).sum()
        g[-1] = (r * opp).sum()
        if not freshness:
            g[-2:] = 0
        return nll, g

    p0 = np.zeros(k)
    p0[0] = np.log(max(Y.mean(), 0.1))
    p0[1] = 0.2
    res = minimize(f, p0, jac=True, method="L-BFGS-B")
    p = res.x
    m = FittedModel(teams=idx, mu=p[0], home=p[1], att=p[2:2 + n], dfn=p[2 + n:2 + 2 * n],
                    b_own=p[-2] if freshness else 0.0, b_opp=p[-1] if freshness else 0.0,
                    freshness=freshness, n_train=len(train))

    # Dixon-Coles rho on actual scores
    lam = np.exp(m.mu + m.home + m.att[h] + m.dfn[a] + m.b_own * own[:len(h)] + m.b_opp * opp[:len(h)])
    mu_ = np.exp(m.mu + m.att[a] + m.dfn[h] + m.b_own * own[len(h):] + m.b_opp * opp[len(h):])
    low = (hg <= 1) & (ag <= 1)

    def nll_rho(rho):
        t = _tau(hg[low], ag[low], lam[low], mu_[low], rho)
        if np.any(t <= 0):
            return 1e9
        return -np.sum(w[low] * np.log(t))

    m.rho = float(minimize_scalar(nll_rho, bounds=(-0.2, 0.2), method="bounded").x)
    return m


def score_matrix(lam: float, mu: float, rho: float, max_goals: int = config.MAX_GOALS) -> np.ndarray:
    g = np.arange(max_goals + 1)
    M = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    M[0, 0] *= 1 - lam * mu * rho
    M[0, 1] *= 1 + lam * rho
    M[1, 0] *= 1 + mu * rho
    M[1, 1] *= 1 - rho
    M = np.clip(M, 0, None)
    return M / M.sum()


def markets(M: np.ndarray) -> dict:
    n = M.shape[0]
    i, j = np.indices(M.shape)
    tot = i + j
    flat = sorted(((M[a, b], f"{a}-{b}") for a in range(n) for b in range(n)), reverse=True)
    return {
        "p_home": float(M[i > j].sum()),
        "p_draw": float(M[i == j].sum()),
        "p_away": float(M[i < j].sum()),
        "p_over25": float(M[tot >= 3].sum()),
        "p_under25": float(M[tot <= 2].sum()),
        "p_btts": float(M[(i > 0) & (j > 0)].sum()),
        "top_scores": ", ".join(f"{s} ({p:.0%})" for p, s in flat[:3]),
    }


def predict_match(m: FittedModel, home: str, away: str, **kw) -> dict:
    lam, mu = m.rates(home, away, **kw)
    out = markets(score_matrix(lam, mu, m.rho))
    out.update(exp_home=lam, exp_away=mu)
    return out
