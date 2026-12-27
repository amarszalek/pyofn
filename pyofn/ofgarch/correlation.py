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