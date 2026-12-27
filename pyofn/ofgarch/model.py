# -*- coding: utf-8 -*-
"""
Fasada F-OF-GARCH: warstwa marginalna (NodeGARCH) + korelacje (CCC/DCC) + symulacja.

    fit = OFGARCH(corr=DCC()).fit(series)
    fc = fit.forecast(5)
    fc.H; fc.defuzzify(); fc.interval('range', 0.9); fc.sample(1000)

Korelacje i próbkowanie działają w układzie kanonicznym (f = gałąź dolna, g = górna).
W układzie skierowanym (corr=None) dostępne są tylko prognozy H i ich defuzyfikacja.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pyofn.ofmodels import OFSeries
from pyofn.ofnumber import scog_array

from .correlation import DCC, CorrFit, gauss_logscore, standardize, to_corr
from .layout import OFCLayout
from .marginal import NodeGARCH, NodeGARCHResult
from .simulate import INNOVATIONS, project_monotone, simulate_paths, whiten

# funkcjonały świecy: (F, G, domain_x) -> wartość po ostatniej osi
FUNCTIONALS = {
    'range': lambda F, G, x: G[..., 0] - F[..., 0],      # szerokość nośnika U(0) - L(0)
    'lower': lambda F, G, x: F[..., 0],
    'upper': lambda F, G, x: G[..., 0],
    'scog': lambda F, G, x: scog_array(F, G, x),         # CoG świecy (nie CoG wariancji H)
}


class OFGARCH:
    """
    layout   : OFCLayout; None -> siatka z danych, układ kanoniczny (skierowany przy corr=None).
    corr     : CCC(...), DCC(...) albo None (sama warstwa marginalna).
    marginal : argumenty NodeGARCH (param, deg, driver, variance_targeting).
    """

    def __init__(self, layout=None, corr=DCC(), **marginal):
        if layout is not None and layout.coords != 'canonical' and corr is not None:
            raise ValueError("warstwa korelacji wymaga układu 'canonical' (albo corr=None)")
        self.layout, self.corr, self.marginal = layout, corr, marginal

    def fit(self, series, long=None):
        """series: OFSeries lub tablica (T, 2, n) w postaci SKIEROWANEJ; long jak w to_matrix."""
        lay = self.layout
        if lay is None:
            coords = 'oriented' if self.corr is None else 'canonical'
            lay = OFCLayout.from_series(series, coords) if isinstance(series, OFSeries) \
                else OFCLayout(np.shape(series)[-1], coords)
        return self.fit_matrix(lay.to_matrix(series, long)[0], lay)

    def fit_matrix(self, y, layout):
        """Jak fit, ale dla gotowej macierzy (T, 2n) w układzie `layout`."""
        mar = NodeGARCH(layout, **self.marginal).fit(y)
        if self.corr is None:
            return OFGARCHResult(layout, mar)
        E, mu, sd = standardize(mar.y, mar.filter()[:-1])
        corr = self.corr.fit(E)
        return OFGARCHResult(layout, mar, corr, mu, sd, whiten(E, corr.corr_path(E)[:-1]))


@dataclass
class OFGARCHResult:
    layout: OFCLayout
    marginal: NodeGARCHResult
    corr: CorrFit = None
    mu: np.ndarray = None                                # średnia i odchylenie e = y / sqrt(h)
    sd: np.ndarray = None
    z: np.ndarray = field(default=None, repr=False)      # wybielone reszty próby uczącej

    def _need_corr(self):
        if self.corr is None:
            raise ValueError('model bez warstwy korelacji: dostępne tylko H i defuzzify')

    def _matrix(self, series, long=None):
        return self.marginal.y if series is None else self.layout.to_matrix(series, long)[0]

    def states(self, y):
        """(h (T+1, d), Q (T+1, d, d) lub None) przy stałych parametrach."""
        h = self.marginal.filter(y)
        if self.corr is None:
            return h, None
        return h, self.corr.q_path(standardize(y, h[:-1], self.mu, self.sd)[0])

    def forecast(self, h=1, series=None, long=None):
        """Prognoza na 1..h kroków po końcu próby uczącej albo podanego szeregu."""
        return next(self.rolling(h, series, long))

    def rolling(self, h=1, series=None, long=None, start=None):
        """Generator prognoz z początków start, ..., T (początek t: znane obserwacje 0..t-1),
        parametry stałe, filtr liczony raz. Domyślnie tylko początek T."""
        if h < 1:
            raise ValueError('horyzont musi być >= 1')
        y = self._matrix(series, long)
        T = y.shape[0]
        start = T if start is None else start
        if not 1 <= start <= T:
            raise ValueError('start musi być w 1..T')
        Q = self.states(y)[1]
        H = self.marginal.forecast_path(h, y)
        for t in range(start, T + 1):
            yield OFGARCHForecast(self, H[t - 1], None if Q is None else Q[t])

    def logscore(self, series=None, long=None):
        """(T,): gaussowska log-gęstość y_t w prognozie jednokrokowej."""
        self._need_corr()
        y = self._matrix(series, long)
        h, Q = self.states(y)
        s = np.sqrt(h[:-1])
        D = s * self.sd
        return gauss_logscore(y, s * self.mu, D[:, :, None] * to_corr(Q[:-1]) * D[:, None, :])

    def simulate(self, T, seed=None, innov='gauss', project=False, burn=500):
        """(T, 2n) w układzie kanonicznym: jedna długa ścieżka od stanu bezwarunkowego.
        project=False: dokładnie model (do ponownej estymacji)."""
        self._need_corr()
        c = self.marginal.coefs
        y = self._paths(c.m, self.corr.Qbar, T + burn, 1, seed, innov)[0, burn:]
        return project_monotone(y) if project else y

    def _paths(self, h1, Q1, steps, n, seed, innov):
        if innov not in INNOVATIONS:
            raise ValueError(f'innov musi być jednym z {INNOVATIONS}')
        # E e^2 = 1: bez tego E y^2 z symulacji rozchodzi się z H, tym bardziej, im dalszy krok
        k = np.sqrt(self.mu ** 2 + self.sd ** 2)
        return simulate_paths(self.marginal.coefs, self.corr, self.mu / k, self.sd / k, h1,
                              Q1, steps, n, np.random.default_rng(seed), self.marginal.model.driver,
                              self.z if innov == 'bootstrap' else None)


@dataclass
class OFGARCHForecast:
    """H (h, 2n): prognozy drugich momentów węzłów; Q1: stan korelacji na pierwszy krok."""
    result: OFGARCHResult
    H: np.ndarray
    Q1: np.ndarray = field(default=None, repr=False)

    def defuzzify(self, method='scog', alpha=0.5):
        """(h,): ostra prognoza zmienności = CoG liczby H (nie świecy)."""
        if method != 'scog':
            raise ValueError("dostępna metoda: 'scog'")
        return self.result.layout.defuzzify(self.H, alpha)

    def sample(self, n=1000, seed=None, innov='bootstrap', project=True):
        """(n, h, 2, n_nodes): łączne ścieżki świec w postaci kanonicznej."""
        r = self.result
        r._need_corr()
        Y = r._paths(self.H[0], self.Q1, self.H.shape[0], n, seed, innov)
        if project:
            Y = project_monotone(Y)
        return Y.reshape(n, self.H.shape[0], 2, r.layout.n_nodes)

    def interval(self, functional='range', level=0.9, n=10000, seed=0, innov='bootstrap',
                 project=True):
        """
        (h, 2): równoogonowy przedział predykcyjny funkcjonału świecy z symulacji.
        functional : nazwa z FUNCTIONALS albo funkcja (F, G, x) -> tablica (n, h).
        Niepewność estymacji parametrów nie jest uwzględniona.
        """
        if not 0 < level < 1:
            raise ValueError('level musi być w (0, 1)')
        if isinstance(functional, str) and functional not in FUNCTIONALS:
            raise ValueError(f'functional musi być funkcją albo jednym z {tuple(FUNCTIONALS)}')
        fun = FUNCTIONALS[functional] if isinstance(functional, str) else functional
        S = self.sample(n, seed, innov, project)
        v = fun(S[:, :, 0], S[:, :, 1], self.result.layout.domain_x)
        return np.quantile(v, [0.5 - level / 2, 0.5 + level / 2], axis=0).T