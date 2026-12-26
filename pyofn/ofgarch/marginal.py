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
from numpy.polynomial import legendre
from scipy.signal import lfilter
from scipy.special import expit

from pyofn.ofnumber import OFNumber

from .layout import OFCLayout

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


def _lagged_ar1(x, beta):
    """o_0 = 0, o_t = x_{t-1} + beta o_{t-1}; x (T, d) -> (T, d); beta (d,) lub skalar."""
    o = np.zeros_like(x)
    if np.ndim(beta) == 0:
        o[1:] = lfilter([1.0], [1.0, -beta], x[:-1], axis=0)
        return o
    for k in range(x.shape[1]):
        o[1:, k] = lfilter([1.0], [1.0, -beta[k]], x[:-1, k])
    return o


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


# ---------------------------------------------------------------------------
# Funkcja celu z gradientem
# ---------------------------------------------------------------------------
class _Problem:
    """Kompozytowa log-wiarygodność w parametrach pełnych v = (theta_rho, theta_pi, log m).
    Postać znormalizowana: g = h / m, w = y^2 / m, g_t = (1-rho) + alpha z_{t-1} + beta g_{t-1}."""

    def __init__(self, y2, B, driver, z_fixed=None):
        self.y2, self.B, self.driver, self.z_fixed = y2, B, driver, z_fixed
        self.T, self.d = y2.shape
        self.q = B.shape[1]

    def _parts(self, v, with_tau):
        q, B = self.q, self.B
        rho, pi = expit(B @ v[:q]), expit(B @ v[q:2 * q])
        one_rho = expit(-(B @ v[:q]))                      # 1 - rho bez utraty cyfr
        m = np.exp(v[2 * q:])
        w = self.y2 / m
        pooled = self.driver == 'pooled'
        if self.z_fixed is not None:
            z = self.z_fixed
        else:
            z = np.broadcast_to(w.mean(1, keepdims=True), w.shape) if pooled else w
        al, be = pi * rho, (1 - pi) * rho
        g = garch_recursion(z, one_rho, al, be, np.ones(self.d))[:-1]
        r = w / g                                          # y^2 / h
        ll = -0.5 * (LOG2PI + np.log(m) + np.log(g) + r)
        e = 0.5 * (r - 1)                                  # d ll / d log h
        # pochodne log h po logit rho, logit pi (w węźle)
        Lr = _lagged_ar1(rho * one_rho * (-1 + pi * z + (1 - pi) * g), be) / g
        Lp = _lagged_ar1(rho * pi * (1 - pi) * (z - g), be) / g
        Lt = None
        if with_tau:
            if pooled:                                     # (T, k, l): d log h_k / d log m_l
                Lt = np.empty((self.T, self.d, self.d))
                for k in range(self.d):
                    Lt[:, k] = _lagged_ar1(-al[k] / self.d * w, be[k]) / g[:, [k]]
                Lt[:, np.arange(self.d), np.arange(self.d)] += 1
            else:                                          # tylko l = k
                Lt = 1 + _lagged_ar1(-al * w, be) / g
        return ll, e, Lr, Lp, Lt

    def grad(self, v, with_tau):
        """(suma ll, gradient) po (theta_rho, theta_pi[, log m])."""
        ll, e, Lr, Lp, Lt = self._parts(v, with_tau)
        out = [self.B.T @ (e * Lr).sum(0), self.B.T @ (e * Lp).sum(0)]
        if with_tau:
            out.append((e * Lt).sum(0) if Lt.ndim == 2 else np.einsum('tk,tkl->l', e, Lt))
        return ll.sum(), np.concatenate(out)

    def node_scores(self, v, with_tau):
        """(T, d, p): wkłady do gradientu od obserwacji t i węzła k."""
        _, e, Lr, Lp, Lt = self._parts(v, with_tau)
        S = [(e * Lr)[..., None] * self.B, (e * Lp)[..., None] * self.B]
        if with_tau:
            if Lt.ndim == 2:
                S.append((e * Lt)[..., None] * np.eye(self.d))
            else:
                S.append(e[..., None] * Lt)
        return np.concatenate(S, axis=2)

    def hessian(self, v, eps=1e-5):
        """Hesjan po wszystkich parametrach v (różnice centralne gradientu, symetryzowane)."""
        p = v.size
        H = np.empty((p, p))
        for j in range(p):
            s = np.zeros(p)
            s[j] = eps
            H[j] = (self.grad(v + s, True)[1] - self.grad(v - s, True)[1]) / (2 * eps)
        return 0.5 * (H + H.T)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class NodeGARCH:
    """
    GARCH(1,1) węzłów OFN.

    layout : OFCLayout; None -> równomierna siatka z d = y.shape[1] (dla param='pointwise'
             i 'crisp' dopuszczalne dowolne d, także d = 1, czyli zwykły GARCH).
    param, deg, basis, driver, variance_targeting : opis w nagłówku modułu.
    """

    def __init__(self, layout=None, param='functional', deg=2, basis='legendre', driver='own',
                 variance_targeting=True):
        if param not in PARAMS:
            raise ValueError(f'param musi być jednym z {PARAMS}')
        if driver not in DRIVERS:
            raise ValueError(f'driver musi być jednym z {DRIVERS}')
        if basis != 'legendre':
            raise ValueError("dostępna baza: 'legendre'")
        if deg < 0:
            raise ValueError('deg musi być >= 0')
        self.layout, self.param, self.deg, self.basis = layout, param, int(deg), basis
        self.driver, self.variance_targeting = driver, bool(variance_targeting)
        if layout is not None and param == 'functional' and deg + 1 > layout.n_nodes:
            raise ValueError('deg + 1 nie może przekraczać liczby węzłów')

    def _check(self, y):
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or y.shape[0] < 1:
            raise ValueError('y musi być macierzą (T, d)')
        if self.layout is not None:
            self.layout.check(y)
        if not np.all(np.isfinite(y)):
            raise ValueError('y zawiera wartości nieskończone lub braki')
        return y

    def _layout(self, d):
        if self.layout is not None:
            return self.layout
        if d % 2:
            raise ValueError('nieparzyste d: podaj layout albo użyj param pointwise/crisp')
        return OFCLayout(d // 2)

    def basis_matrix(self, d=None):
        """(d, q): wiersz k to baza węzła k dla logit rho i (osobno) logit pi."""
        d = self.layout.d if d is None else d
        if self.param == 'pointwise':
            return np.eye(d)
        if self.param == 'crisp':
            return np.ones((d, 1))
        lay = self._layout(d)
        if self.deg + 1 > lay.n_nodes:
            raise ValueError('deg + 1 nie może przekraczać liczby węzłów')
        V = legendre.legvander(2 * lay.domain_x - 1, self.deg)
        return np.block([[V, np.zeros_like(V)], [np.zeros_like(V), V]])

    # -- przy zadanych współczynnikach --
    def coefs(self, theta, m):
        """theta = (theta_rho, theta_pi) i m (d,) -> NodeCoefs."""
        m = np.atleast_1d(np.asarray(m, dtype=float))
        B = self.basis_matrix(m.size)
        q = B.shape[1]
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (2 * q,):
            raise ValueError(f'theta musi mieć długość {2 * q}')
        rho, pi = expit(B @ theta[:q]), expit(B @ theta[q:])
        return NodeCoefs(m * expit(-(B @ theta[:q])), pi * rho, (1 - pi) * rho)

    def filter(self, y, coefs, h0=None):
        """h (T+1, d): h[t] dla obserwacji t, h[T] = prognoza na krok po próbie.
        h0 domyślnie = bezwarunkowy drugi moment omega / (1 - rho)."""
        y = self._check(y)
        if coefs.omega.size != y.shape[1]:
            raise ValueError('liczba współczynników różna od liczby węzłów')
        u = y ** 2
        if self.driver == 'pooled':
            u = coefs.m * (u / coefs.m).mean(1, keepdims=True)
        return garch_recursion(u, coefs.omega, coefs.alpha, coefs.beta,
                               coefs.m if h0 is None else h0)

    def loglik(self, y, coefs, h0=None, per_node=False):
        """Suma gaussowskich log-wiarygodności węzłów (albo tablica (T, d) składników)."""
        y = self._check(y)
        h = self.filter(y, coefs, h0)[:-1]
        ll = -0.5 * (LOG2PI + np.log(h) + y ** 2 / h)
        return ll if per_node else float(ll.sum())

    def forecast_path(self, y, coefs, h, h0=None):
        """(T, h, d): [t, j] = E_t h_{t+1+j}, prognozy z każdego dnia próby."""
        if h < 1:
            raise ValueError('horyzont musi być >= 1')
        c = coefs
        h1 = self.filter(y, c, h0)[1:]
        out = np.empty((h1.shape[0], h, h1.shape[1]))
        out[:, 0] = h1
        for j in range(1, h):
            prev = out[:, j - 1]
            if self.driver == 'own':
                out[:, j] = c.omega + c.rho * prev
            else:
                out[:, j] = (c.omega + c.alpha * c.m * (prev / c.m).mean(1, keepdims=True)
                             + c.beta * prev)
        return out

    def forecast(self, y, coefs, h, h0=None):
        """(h, d): prognozy drugich momentów na 1..h kroków po ostatniej obserwacji."""
        return self.forecast_path(y, coefs, h, h0)[-1]
