# -*- coding: utf-8 -*-
"""
Warstwa marginalna F-OF-GARCH: GARCH(1,1) drugich momentów węzłów, estymacja QML kompozytową.

    h_{t,k} = m_k (1 - rho_k) + alpha_k u_{t-1,k} + beta_k h_{t-1,k}
    alpha_k = pi_k rho_k,  beta_k = (1 - pi_k) rho_k,  h_{0,k} = m_k
  bodziec:  'own'    u_{t,k} = y_{t,k}^2                      (OF-GARCH z artykułu 2018)
            'pooled' u_{t,k} = m_k * mean_j(y_{t,j}^2 / m_j)  (nielokalny, poza arytmetyką OFN)
  logit rho = B theta_rho,  logit pi = B theta_pi, z bazą B:
            'pointwise'  B = I (osobne parametry każdego węzła, jak w artykule)
            'functional' wielomiany stopnia deg w x, osobno dla gałęzi
            'crisp'      B = 1 (współczynniki ostre, wspólne dla gałęzi)
  m: średnia y^2 z próby (variance_targeting=True) albo wolny parametr w każdym węźle.

Funkcja celu to suma gaussowskich log-wiarygodności węzłów z zerową średnią. Zależność między
węzłami nie psuje zgodności, ale psuje błędy "naiwne", stąd kowariancja kanapkowa.
Gradient jest analityczny; hesjan to różnice centralne gradientu analitycznego.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from pyofn.ofnumber import OFNumber

LOG2PI = np.log(2 * np.pi)
PARAMS = ('pointwise', 'functional', 'crisp')
DRIVERS = ('own', 'pooled')


# ---------------------------------------------------------------------------
# Rekurencje
# ---------------------------------------------------------------------------
def garch_recursion(u, omega, alpha, beta, h0):
    """h_t = omega + alpha u_{t-1} + beta h_{t-1}; u (T, d) -> h (T+1, d), ostatni wiersz to
    prognoza na jeden krok po próbie."""
    x = omega + alpha * u
    h = np.empty((u.shape[0] + 1, u.shape[1]))
    h[0] = h0
    for k in range(u.shape[1]):
        h[1:, k] = lfilter([1.0], [1.0, -beta[k]], x[:, k], zi=[beta[k] * h[0, k]])[0]
    return h


# ---------------------------------------------------------------------------
# Współczynniki
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NodeCoefs:
    """Współczynniki GARCH(1,1) węzłów, każdy (d,); odpowiadają OFN A0, A1, B1 artykułu."""
    omega: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    def __post_init__(self):
        vals = [np.atleast_1d(np.asarray(v, dtype=float)) for v in (self.omega, self.alpha, self.beta)]
        if not (vals[0].ndim == 1 and vals[0].shape == vals[1].shape == vals[2].shape):
            raise ValueError('omega, alpha, beta muszą być wektorami tej samej długości')
        if np.any(vals[0] <= 0) or np.any(vals[1] < 0) or np.any(vals[2] < 0):
            raise ValueError('wymagane omega > 0, alpha >= 0, beta >= 0 w każdym węźle')
        for name, v in zip(('omega', 'alpha', 'beta'), vals):
            object.__setattr__(self, name, v)

    @property
    def rho(self):
        return self.alpha + self.beta

    @property
    def pi(self):
        return self.alpha / self.rho

    @property
    def m(self):
        """Bezwarunkowy drugi moment węzła; istnieje tylko przy rho < 1."""
        if np.any(self.rho >= 1):
            raise ValueError('rho >= 1: drugi moment bezwarunkowy nie istnieje')
        return self.omega / (1 - self.rho)

    @classmethod
    def from_ofn(cls, a0, a1, b1):
        return cls(*(o.to_array('hstack') for o in (a0, a1, b1)))

    def to_ofn(self, layout):
        """(A0, A1, B1) jako OFNumber na siatce układu."""
        out = []
        for v in (self.omega, self.alpha, self.beta):
            f, g = layout.split(v)
            out.append(OFNumber(f.copy(), g.copy(), domain_x=layout.domain_x))
        return tuple(out)

# -*- coding: utf-8 -*-
"""
Warstwa marginalna F-OF-GARCH: GARCH(1,1) drugich momentów węzłów, estymacja QML kompozytową.

    h_{t,k} = m_k (1 - rho_k) + alpha_k u_{t-1,k} + beta_k h_{t-1,k}
    alpha_k = pi_k rho_k,  beta_k = (1 - pi_k) rho_k,  h_{0,k} = m_k
  bodziec:  'own'    u_{t,k} = y_{t,k}^2                      (OF-GARCH z artykułu 2018)
            'pooled' u_{t,k} = m_k * mean_j(y_{t,j}^2 / m_j)  (nielokalny, poza arytmetyką OFN)
  logit rho = B theta_rho,  logit pi = B theta_pi, z bazą B:
            'pointwise'  B = I (osobne parametry każdego węzła, jak w artykule)
            'functional' wielomiany stopnia deg w x, osobno dla gałęzi
            'crisp'      B = 1 (współczynniki ostre, wspólne dla gałęzi)
  m: średnia y^2 z próby (variance_targeting=True) albo wolny parametr w każdym węźle.

Funkcja celu to suma gaussowskich log-wiarygodności węzłów z zerową średnią. Zależność między
węzłami nie psuje zgodności, ale psuje błędy "naiwne", stąd kowariancja kanapkowa.
Gradient jest analityczny; hesjan to różnice centralne gradientu analitycznego.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from pyofn.ofnumber import OFNumber

LOG2PI = np.log(2 * np.pi)
PARAMS = ('pointwise', 'functional', 'crisp')
DRIVERS = ('own', 'pooled')


# ---------------------------------------------------------------------------
# Rekurencje
# ---------------------------------------------------------------------------
def garch_recursion(u, omega, alpha, beta, h0):
    """h_t = omega + alpha u_{t-1} + beta h_{t-1}; u (T, d) -> h (T+1, d), ostatni wiersz to
    prognoza na jeden krok po próbie."""
    x = omega + alpha * u
    h = np.empty((u.shape[0] + 1, u.shape[1]))
    h[0] = h0
    for k in range(u.shape[1]):
        h[1:, k] = lfilter([1.0], [1.0, -beta[k]], x[:, k], zi=[beta[k] * h[0, k]])[0]
    return h


# ---------------------------------------------------------------------------
# Współczynniki
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NodeCoefs:
    """Współczynniki GARCH(1,1) węzłów, każdy (d,); odpowiadają OFN A0, A1, B1 artykułu."""
    omega: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    def __post_init__(self):
        vals = [np.atleast_1d(np.asarray(v, dtype=float)) for v in (self.omega, self.alpha, self.beta)]
        if not (vals[0].ndim == 1 and vals[0].shape == vals[1].shape == vals[2].shape):
            raise ValueError('omega, alpha, beta muszą być wektorami tej samej długości')
        if np.any(vals[0] <= 0) or np.any(vals[1] < 0) or np.any(vals[2] < 0):
            raise ValueError('wymagane omega > 0, alpha >= 0, beta >= 0 w każdym węźle')
        for name, v in zip(('omega', 'alpha', 'beta'), vals):
            object.__setattr__(self, name, v)

    @property
    def rho(self):
        return self.alpha + self.beta

    @property
    def pi(self):
        return self.alpha / self.rho

    @property
    def m(self):
        """Bezwarunkowy drugi moment węzła; istnieje tylko przy rho < 1."""
        if np.any(self.rho >= 1):
            raise ValueError('rho >= 1: drugi moment bezwarunkowy nie istnieje')
        return self.omega / (1 - self.rho)

    @classmethod
    def from_ofn(cls, a0, a1, b1):
        return cls(*(o.to_array('hstack') for o in (a0, a1, b1)))

    def to_ofn(self, layout):
        """(A0, A1, B1) jako OFNumber na siatce układu."""
        out = []
        for v in (self.omega, self.alpha, self.beta):
            f, g = layout.split(v)
            out.append(OFNumber(f.copy(), g.copy(), domain_x=layout.domain_x))
        return tuple(out)