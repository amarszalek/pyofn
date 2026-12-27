# -*- coding: utf-8 -*-
"""
Warstwa korelacji F-OF-GARCH: CCC i DCC(1,1) na standaryzowanych resztach węzłów.

    e_t = y_t / sqrt(h_t),   E_t = (e_t - mu) / sd              (standaryzacja z próby)
    Q_t = (1 - a - b) Qbar + a E_{t-1} E_{t-1}' + b Q_{t-1},    Q_0 = Qbar
    P_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}
    Qbar = (1 - shrink) corr(E) + shrink I
  CCC to przypadek a = b = 0, a CCC(shrink=1) to węzły niezależne (P = I).

Dodatnie `a` nie dowodzi dynamiki korelacji: estymator daje a > 0 także na danych iid
(zob. test na danych permutowanych).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import expit

LOG2PI = np.log(2 * np.pi)
ESTIMATORS = ('cl_adjacent', 'full')
STARTS = ((3.0, -3.0), (2.0, -1.5), (4.0, -4.0))     # (logit(a + b), logit(a / (a + b)))


def standardize(y, h, mu=None, sd=None):
    """E = (y / sqrt(h) - mu) / sd; bez podanych mu, sd liczone są z próby. -> (E, mu, sd)"""
    e = y / np.sqrt(h)
    if mu is None:
        mu, sd = e.mean(0), e.std(0)
    return (e - mu) / sd, mu, sd


def shrink_corr(E, shrink=0.001):
    C = np.corrcoef(E, rowvar=False)
    return (1 - shrink) * C + shrink * np.eye(C.shape[0])


def dcc_recursion(x, q0, a, b):
    """q_t = (1-a-b) q0 + a x_{t-1} + b q_{t-1}, q_0 = q0; x (T, k) -> q (T+1, k)."""
    q = np.empty((x.shape[0] + 1, x.shape[1]))
    q[0] = q0
    q[1:] = lfilter([1.0], [1.0, -b], (1 - a - b) * q0 + a * x, axis=0, zi=b * q[:1])[0]
    return q


def to_corr(Q):
    """Q (..., d, d) -> macierze korelacji."""
    s = np.sqrt(np.einsum('...kk->...k', Q))
    return Q / s[..., :, None] / s[..., None, :]


def gauss_logscore(y, mean, cov):
    """(T,): log-gęstość N(mean_t, cov_t) w punkcie y_t."""
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (y - mean)[..., None])[..., 0]
    return (-0.5 * (y.shape[-1] * LOG2PI + (z ** 2).sum(-1))
            - np.log(np.einsum('...kk->...k', L)).sum(-1))


@dataclass
class CorrFit:
    """Dopasowana warstwa korelacji; CCC ma a = b = 0."""
    Qbar: np.ndarray
    a: float = 0.0
    b: float = 0.0
    objective: float = np.nan       # maksimum funkcji celu danego estymatora
    estimator: str = 'ccc'

    def q_path(self, E):
        """Q_t dla t = 0..T, (T+1, d, d); ostatnia macierz to prognoza na krok po próbie."""
        T, d = E.shape
        if self.a == 0:
            return np.broadcast_to(self.Qbar, (T + 1, d, d))
        x = (E[:, :, None] * E[:, None, :]).reshape(T, d * d)
        return dcc_recursion(x, self.Qbar.ravel(), self.a, self.b).reshape(T + 1, d, d)

    def corr_path(self, E):
        """P_t dla t = 0..T, (T+1, d, d)."""
        return to_corr(self.q_path(E))

    def loglik(self, E):
        """Pełna gaussowska log-wiarygodność E (suma po t)."""
        return float(gauss_logscore(E, 0.0, self.corr_path(E)[:-1]).sum())


class CCC:
    """Stała korelacja węzłów."""

    def __init__(self, shrink=0.001):
        if not 0 <= shrink <= 1:
            raise ValueError('shrink musi być w [0, 1]')
        self.shrink = shrink

    def fit(self, E):
        out = CorrFit(shrink_corr(E, self.shrink))
        out.objective = out.loglik(E)
        return out


class DCC(CCC):
    """
    DCC(1,1) z celowaniem w Qbar.
    estimator : 'cl_adjacent' - wiarygodność kompozytowa par sąsiednich węzłów,
                'full'        - pełna wiarygodność gaussowska.
    """

    def __init__(self, estimator='cl_adjacent', shrink=0.001):
        super().__init__(shrink)
        if estimator not in ESTIMATORS:
            raise ValueError(f'estimator musi być jednym z {ESTIMATORS}')
        self.estimator = estimator

    def fit(self, E):
        T, d = E.shape
        if d < 2:
            raise ValueError('DCC wymaga co najmniej 2 węzłów')
        Qbar = shrink_corr(E, self.shrink)
        if self.estimator == 'full':
            def ll(a, b):
                return CorrFit(Qbar, a, b).loglik(E)
        else:
            z1, z2 = E[:, :-1], E[:, 1:]
            x = np.hstack([E ** 2, z1 * z2])
            q0 = np.r_[np.diag(Qbar), np.diag(Qbar, 1)]

            def ll(a, b):
                q = dcc_recursion(x, q0, a, b)[:-1]
                r = q[:, d:] / np.sqrt(q[:, :d - 1] * q[:, 1:d])
                one = 1 - r ** 2
                return (-LOG2PI - 0.5 * np.log(one)
                        - (z1 ** 2 - 2 * r * z1 * z2 + z2 ** 2) / (2 * one)).sum()

        def ab(t):
            s, w = expit(t)
            return s * w, s * (1 - w)

        best = min((minimize(lambda t: -ll(*ab(t)) / T, t0, method='L-BFGS-B',
                             bounds=[(-10, 10)] * 2) for t0 in STARTS), key=lambda r: r.fun)
        a, b = ab(best.x)
        return CorrFit(Qbar, float(a), float(b), -best.fun * T, self.estimator)