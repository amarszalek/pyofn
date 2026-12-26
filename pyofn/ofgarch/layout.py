# -*- coding: utf-8 -*-
"""Układ węzłów: szereg OFN <-> macierz (T, 2n) = [f(x_0..x_{n-1}) | g(x_0..x_{n-1})]."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pyofn.ofmodels import OFSeries
from pyofn.ofnumber import scog_array

COORDS = ('oriented', 'canonical')


@dataclass(frozen=True, eq=False)
class OFCLayout:
    """
    n_nodes  : liczba węzłów na gałąź; wymiar wektora obserwacji d = 2 * n_nodes.
    coords   : 'oriented'  - gałęzie tak, jak w OFN (OF-GARCH z artykułu 2018),
               'canonical' - f = gałąź dolna, g = górna; orientacja zapisana osobno.
    domain_x : (n_nodes,) siatka poziomów, domyślnie równomierna na [0, 1].
    """
    n_nodes: int
    coords: str = 'oriented'
    domain_x: np.ndarray = None

    def __post_init__(self):
        if self.coords not in COORDS:
            raise ValueError(f'coords musi być jednym z {COORDS}')
        if self.n_nodes < 1:
            raise ValueError('n_nodes musi być >= 1')
        x = np.linspace(0.0, 1.0, self.n_nodes) if self.domain_x is None \
            else np.array(self.domain_x, dtype=float)
        if x.shape != (self.n_nodes,):
            raise ValueError('domain_x musi mieć długość n_nodes')
        if np.any(np.diff(x) <= 0) or x[0] < 0 or x[-1] > 1:
            raise ValueError('domain_x musi być rosnąca i zawarta w [0, 1]')
        x.setflags(write=False)
        object.__setattr__(self, 'domain_x', x)

    @classmethod
    def from_series(cls, series, coords='oriented'):
        """Układ z siatką odczytaną z pierwszego elementu OFSeries."""
        if len(series) == 0:
            raise ValueError('pusty szereg')
        x = series[0].branch_f.domain_x
        return cls(len(x), coords, x)

    @property
    def d(self):
        return 2 * self.n_nodes

    def __eq__(self, other):
        return (isinstance(other, OFCLayout) and self.coords == other.coords
                and np.array_equal(self.domain_x, other.domain_x))

    def __hash__(self):
        return hash((self.coords, self.domain_x.tobytes()))

    # -- OFN -> macierz --
    def to_matrix(self, series, long=None):
        """
        series : OFSeries albo tablica (T, 2, n) w postaci SKIEROWANEJ (jak empirical_batch
                 z coords='oriented').
        long   : opcjonalny bit orientacji (T,), np. EmpiricalBatch.long. Bez niego orientacja
                 jest odczytywana z nośnika (f(0) < g(0) -> long); liczby nierozstrzygnięte
                 (f(0) = g(0)) dostają long = True i nie są zamieniane.
        Zwraca (Y, long): Y (T, 2n) w układzie `coords` oraz bit orientacji (T,).
        """
        if isinstance(series, OFSeries):
            for o in series.values:
                if not (np.array_equal(o.branch_f.domain_x, self.domain_x)
                        and np.array_equal(o.branch_g.domain_x, self.domain_x)):
                    raise ValueError('siatka szeregu różni się od domain_x układu '
                                     '(użyj OFNumber.change_domain)')
            arr = series.to_numpy_3d()
        else:
            arr = np.asarray(series, dtype=float)
        if arr.ndim != 3 or arr.shape[1:] != (2, self.n_nodes):
            raise ValueError(f'oczekiwano OFSeries lub tablicy (T, 2, {self.n_nodes})')
        s = np.sign(arr[:, 1, 0] - arr[:, 0, 0])
        if long is None:
            long = s >= 0
        else:
            long = np.asarray(long)
            if long.shape != (arr.shape[0],) or not np.all((long == 0) | (long == 1)):
                raise ValueError('long musi być wektorem (T,) wartości logicznych')
            long = long.astype(bool)
            if np.any((s != 0) & ((s > 0) != long)):
                raise ValueError('bit long sprzeczny z orientacją liczb: czy dane nie są już '
                                 'w postaci kanonicznej?')
        arr = arr.copy()
        if self.coords == 'canonical':
            arr[~long] = arr[~long][:, ::-1]
        return arr.reshape(arr.shape[0], self.d), long

    # -- macierz -> OFN --
    def to_array(self, Y, long=None):
        """(T, 2n) w układzie `coords` -> (T, 2, n) w postaci skierowanej. W układzie
        kanonicznym zwroty wymagają bitu `long`; bez niego zostaje postać kanoniczna
        (np. dla prognoz H, które orientacji świecy nie mają)."""
        Y = self.check(Y)
        arr = Y.reshape(-1, 2, self.n_nodes).copy()
        if self.coords == 'canonical' and long is not None:
            long = np.asarray(long).astype(bool)
            if long.shape != (arr.shape[0],):
                raise ValueError('long musi mieć długość T')
            arr[~long] = arr[~long][:, ::-1]
        return arr

    def to_series(self, Y, long=None):
        return OFSeries.from_numpy_3d(self.to_array(Y, long), self.domain_x)

    def check(self, Y):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim != 2 or Y.shape[1] != self.d:
            raise ValueError(f'oczekiwano macierzy (T, {self.d})')
        return Y

    def split(self, Y):
        """[f | g] -> (F, G) po ostatniej osi; działa też dla prognoz (T, H, 2n)."""
        Y = np.asarray(Y, dtype=float)
        if Y.shape[-1] != self.d:
            raise ValueError(f'ostatnia oś musi mieć długość {self.d}')
        return Y[..., :self.n_nodes], Y[..., self.n_nodes:]

    def defuzzify(self, Y, alpha=0.5):
        """CoG całkowany trapezami (pyofn.scog_array): jedyna defuzyfikacja w pyofn.ofgarch."""
        if self.n_nodes < 2:
            raise ValueError('CoG wymaga co najmniej 2 węzłów')
        F, G = self.split(Y)
        return scog_array(F, G, self.domain_x, alpha=alpha)