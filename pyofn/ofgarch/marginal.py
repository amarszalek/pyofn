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

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import null_space
from scipy.optimize import brentq, minimize
from scipy.signal import lfilter
from scipy.special import expit
from scipy.stats import chi2, norm

from pyofn.ofnumber import OFNumber

from .layout import OFCLayout

LOG2PI = np.log(2 * np.pi)
PARAMS = ('pointwise', 'functional', 'crisp')
DRIVERS = ('own', 'pooled')
STARTS = ((3.0, -2.2), (4.5, -3.0), (1.5, -1.0))     # (logit rho, logit pi)
BOUND = 15.0
COV_KINDS = ('sandwich', 'plugin', 'naive')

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


def _maximize(prob, tau, free_tau, starts, offset=None, N=None):
    """Maksymalizacja po v = offset + N phi (domyślnie bez ograniczeń liniowych)."""
    q, T = prob.q, prob.T
    k = 2 * q + (prob.d if free_tau else 0)
    offset = np.zeros(k) if offset is None else offset
    N = np.eye(k) if N is None else N

    def f(phi):
        v = offset + N @ phi
        ll, g = prob.grad(v if free_tau else np.concatenate([v, tau]), free_tau)
        if not np.isfinite(ll):
            return 1e10, np.zeros_like(phi)
        return -ll / T, -(N.T @ g) / T

    best = None
    for s in starts:
        r = minimize(f, s, jac=True, method='L-BFGS-B', bounds=[(-2 * BOUND, 2 * BOUND)] * len(s),
                     options=dict(maxiter=2000, maxfun=5000, ftol=1e-13, gtol=1e-7))
        if best is None or r.fun < best.fun:
            best = r
    gmax = float(np.max(np.abs(best.jac), initial=0.0))
    return offset + N @ best.x, -best.fun * T, gmax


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

    def param_names(self, d=None):
        d = self.layout.d if d is None else d
        if self.param == 'crisp':
            s = ['']
        elif self.param == 'functional':
            s = [f'{b},P{j}' for b in 'fg' for j in range(self.deg + 1)]
        elif d % 2:
            s = [str(k) for k in range(d)]
        else:
            s = [f'{b},{i}' for b in 'fg' for i in range(d // 2)]
        names = [f'logit {p}' + (f'[{i}]' if i else '') for p in ('rho', 'pi') for i in s]
        return names if self.variance_targeting else names + [f'log m[{k}]' for k in range(d)]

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

    # -- estymacja --
    def fit(self, y, starts=STARTS):
        y = self._check(y)
        T, d = y.shape
        B = self.basis_matrix(d)
        q = B.shape[1]
        if T <= 2 * q:
            raise ValueError('za krótka próba')
        y2 = y ** 2
        m = y2.mean(0)
        if np.any(m <= 0):
            raise ValueError(f'węzły stale równe zero: {np.flatnonzero(m <= 0).tolist()}')
        tau, free = np.log(m), not self.variance_targeting
        prob = _Problem(y2, B, self.driver)
        const = np.zeros(q)  # logit = stała we wszystkich węzłach
        const[[0, self.deg + 1] if self.param == 'functional' else slice(None)] = 1

        if self.param == 'pointwise' and (self.driver == 'own' or not free):
            # cel jest sumą po węzłach -> d małych zadań, jak w artykule
            zf = None if self.driver == 'own' else (y2 / m).mean(1, keepdims=True)
            v = np.empty(3 * d)
            gmax = 0.0
            for k in range(d):
                sub = _Problem(y2[:, [k]], np.ones((1, 1)), 'own', zf)
                st = [np.r_[s, tau[k]] if free else np.array(s) for s in starts]
                vk, _, gk = _maximize(sub, tau[[k]], free, st)
                v[[k, d + k]] = vk[:2]
                v[2 * d + k] = vk[2] if free else tau[k]
                gmax = max(gmax, gk)
        else:
            st = [np.concatenate([s[0] * const, s[1] * const] + ([tau] if free else []))
                for s in starts]
            v, _, gmax = _maximize(prob, tau, free, st)
            if not free:
                v = np.concatenate([v, tau])
        res = NodeGARCHResult(self, y, v, prob, gmax)
        if not res.converged:
            warnings.warn(f'NodeGARCH.fit: gradient {gmax:.1e} (na obserwację) w punkcie końcowym',
                          RuntimeWarning, stacklevel=2)
        return res


# ---------------------------------------------------------------------------
# Wynik
# ---------------------------------------------------------------------------
@dataclass
class NodeGARCHResult:
    """Dopasowany model. `params` to theta = (theta_rho, theta_pi), a bez celowania w wariancję
    dodatkowo log m węzłów."""
    model: NodeGARCH
    y: np.ndarray
    v: np.ndarray
    _prob: _Problem = field(repr=False)
    grad_max: float = 0.0
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def q(self):
        return self._prob.q

    @property
    def params(self):
        return self.v[:2 * self.q] if self.model.variance_targeting else self.v

    @property
    def names(self):
        return self.model.param_names(self.y.shape[1])

    @property
    def m(self):
        return np.exp(self.v[2 * self.q:])

    @property
    def coefs(self):
        return self.model.coefs(self.v[:2 * self.q], self.m)

    @property
    def converged(self):
        return self.grad_max < 1e-4

    def filter(self, y=None):
        return self.model.filter(self.y if y is None else y, self.coefs)

    def loglik(self, y=None, per_node=False):
        return self.model.loglik(self.y if y is None else y, self.coefs, per_node=per_node)

    def forecast(self, h, y=None):
        return self.model.forecast(self.y if y is None else y, self.coefs, h)

    def forecast_path(self, h, y=None):
        return self.model.forecast_path(self.y if y is None else y, self.coefs, h)

    # -- wnioskowanie --
    def _hessian(self):
        if 'H' not in self._cache:
            self._cache['H'] = self._prob.hessian(self.v)
        return self._cache['H']

    def _bread(self):
        """Odwrotność J = -(hesjan sumy log-wiarygodności) po estymowanych parametrach."""
        p = self.params.size
        J = -self._hessian()[:p, :p]
        if np.linalg.eigvalsh(J)[0] <= 0:
            warnings.warn('hesjan nie jest ujemnie określony: kowariancja niewiarygodna '
                          '(parametr na brzegu albo słabo identyfikowany)', RuntimeWarning, stacklevel=3)
        return np.linalg.inv(J)

    def _target_influence(self):
        """(T, d): przyczynki do log m_hat - log m. Średnia y^2 jest skorelowana w czasie, ale
        z równania GARCH m_hat/m - 1 = A * mean_t(v_t) + O(1/T), v = (y^2 - h)/m, a v_t to
        przyrosty martyngałowe, więc nie trzeba HAC."""
        c = self.coefs
        v = (self.y ** 2 - self.filter()[:-1]) / c.m
        if self.model.driver == 'own':
            return v * (1 - c.beta) / (1 - c.rho)
        d = v.shape[1]
        return np.linalg.solve(np.eye(d) - np.outer(c.alpha / (1 - c.beta), np.ones(d) / d), v.T).T

    def cov(self, kind='sandwich'):
        """
        Kowariancja `params`:
        'sandwich' - J^-1 K J^-1 z wyników zsumowanych po węzłach; przy celowaniu w wariancję
                     K uwzględnia też błąd estymacji m (wymaga skończonego E y^4);
        'plugin'   - jak wyżej, ale m traktowane jak znane (kod referencyjny ofgarch_mv);
        'naive'    - m znane i węzły traktowane jak niezależne.
        """
        if kind not in COV_KINDS:
            raise ValueError(f'kind musi być jednym z {COV_KINDS}')
        if kind not in self._cache:
            vt = self.model.variance_targeting
            S = self._prob.node_scores(self.v, not vt)
            if kind == 'naive':
                X = S.reshape(-1, S.shape[2])
            else:
                X = S.sum(1)
                if vt and kind == 'sandwich':
                    p = X.shape[1]
                    X = X + self._target_influence() @ self._hessian()[p:, :p] / X.shape[0]
            Ji = self._bread()
            self._cache[kind] = Ji @ (X.T @ X) @ Ji
        return self._cache[kind].copy()

    def se(self, kind='sandwich'):
        return np.sqrt(np.diag(self.cov(kind)))

    def wald(self, R, r=None, kind='sandwich'):
        """Test Walda H0: R params = r. R może obejmować samą dynamikę (2q kolumn)."""
        R = np.atleast_2d(np.asarray(R, dtype=float))
        p = self.params.size
        if R.shape[1] == 2 * self.q < p:
            R = np.hstack([R, np.zeros((R.shape[0], p - R.shape[1]))])
        if R.shape[1] != p:
            raise ValueError(f'R musi mieć {p} kolumn')
        df = np.linalg.matrix_rank(R)
        if df < R.shape[0]:
            raise ValueError('wiersze R są liniowo zależne')
        g = R @ self.params - (0 if r is None else np.asarray(r, dtype=float))
        W = float(g @ np.linalg.solve(R @ self.cov(kind) @ R.T, g))
        return dict(W=W, df=int(df), p=float(chi2.sf(W, df)))

    def _direction(self, target):
        """target: ('rho'|'pi', węzeł) | indeks parametru | wektor a -> (a, czy skala logit)."""
        p = self.params.size
        a = np.zeros(p)
        if isinstance(target, tuple):
            name, k = target
            i = {'rho': 0, 'pi': self.q}[name]
            a[i:i + self.q] = self._prob.B[k]
            return a, True
        if np.ndim(target) == 0:
            a[target] = 1
            return a, False
        a = np.asarray(target, dtype=float)
        if a.shape != (p,):
            raise ValueError(f'wektor kierunku musi mieć długość {p}')
        return a, False

    def interval(self, target, level=0.95, method='wald', kind='sandwich'):
        """
        Przedział ufności dla a'params. target: ('rho', k) lub ('pi', k) = trwałość / udział ARCH
        w węźle k (wynik w skali rho / pi), indeks parametru albo wektor a (skala params).
        method='profile': {c : 2 [l_max - l_profil(c)] <= lambda chi2_1}, gdzie
        lambda = a'Va / a'J^-1 a koryguje to, że cel nie jest wiarygodnością. Koniec
        przedziału bez rozwiązania w zakresie logitu +-30 to nieskończoność (rho = 0 lub 1).
        """
        a, logit = self._direction(target)
        c0 = float(a @ self.params)
        va = float(a @ self.cov(kind) @ a)
        if method == 'wald':
            z = norm.ppf(0.5 + level / 2)
            lo, hi = c0 - z * np.sqrt(va), c0 + z * np.sqrt(va)
        elif method == 'profile':
            lo, hi = self._profile(a, c0, va, level)
        else:
            raise ValueError("method musi być 'wald' albo 'profile'")
        return (float(expit(lo)), float(expit(hi))) if logit else (float(lo), float(hi))

    def profile_loglik(self, target, value):
        """max log-wiarygodności kompozytowej przy a'params = value (skala logit dla rho, pi)."""
        a, _ = self._direction(target)
        return self._profile_ll(a, float(value), null_space(a[None]), None)[0]

    def _profile_ll(self, a, c, N, phi):
        free = not self.model.variance_targeting
        x0 = self.params
        off = x0 + (c - a @ x0) * a / (a @ a)
        starts = [np.zeros(N.shape[1])] if phi is None else [phi]
        v, ll, _ = _maximize(self._prob, self.v[2 * self.q:], free, starts, off, N)
        return ll, N.T @ (v - off)

    def _profile(self, a, c0, va, level):
        naive = float(a @ self._bread() @ a)
        crit = va / naive * chi2.ppf(level, 1)
        N = null_space(a[None])
        tau, free = self.v[2 * self.q:], not self.model.variance_targeting
        lmax = self._prob.grad(self.v if free else np.concatenate([self.params, tau]), free)[0]
        ends = []
        for sgn in (-1, 1):
            state, memo = {'phi': None}, {c0: -crit}

            def dev(c):
                # wartości zapamiętane: ciepły start sprawia, że powtórne liczenie w tym samym
                # punkcie mogłoby dać minimalnie inny wynik i zepsuć zmianę znaku dla brentq
                if c not in memo:
                    ll, state['phi'] = self._profile_ll(a, c, N, state['phi'])
                    memo[c] = 2 * (lmax - ll) - crit
                return memo[c]

            step, prev, end = np.sqrt(va), c0, None
            cur = c0 + sgn * step
            while abs(cur) < 2 * BOUND:
                if dev(cur) > 0:
                    end = brentq(dev, *sorted((prev, cur)), xtol=1e-4)
                    break
                prev, step = cur, 1.5 * step
                cur = cur + sgn * step
            ends.append(sgn * np.inf if end is None else end)
        return ends

    def summary(self, kind='sandwich', level=0.95):
        """Tabela tekstowa: parametry, błędy i przedziały oraz współczynniki w węzłach."""
        z = norm.ppf(0.5 + level / 2)
        se, c, M = self.se(kind), self.coefs, self.model
        opis = M.param + (f' (deg={M.deg})' if M.param == 'functional' else '')
        out = [f'NodeGARCH {opis}, bodziec {M.driver}, m: '
               f'{"celowanie" if M.variance_targeting else "estymowane"}',
               f'T = {self.y.shape[0]}, węzły = {self.y.shape[1]}, parametry = {self.params.size}, '
               f'log-wiar. kompozytowa = {self.loglik():.3f}, '
               f'zbieżność: {"tak" if self.converged else "NIE"}',
               f'{"parametr":<18}{"ocena":>10}{"błąd":>10}{"dół":>10}{"góra":>10}   ({kind}, {level:.0%})']
        for n, b, s in zip(self.names, self.params, se):
            out.append(f'{n:<18}{b:>10.4f}{s:>10.4f}{b - z * s:>10.4f}{b + z * s:>10.4f}')
        out.append(f'{"węzeł":<18}{"omega":>10}{"alpha":>10}{"beta":>10}{"rho":>10}')
        for k in range(c.omega.size):
            out.append(f'{k:<18}{c.omega[k]:>10.4f}{c.alpha[k]:>10.4f}{c.beta[k]:>10.4f}{c.rho[k]:>10.4f}')
        return '\n'.join(out)
