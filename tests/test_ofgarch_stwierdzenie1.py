# -*- coding: utf-8 -*-
"""Stwierdzenie 1: dyskretny OF-GARCH(1,1) policzony arytmetyką OFN jest tym samym modelem co
układ d = 2n skalarnych GARCH(1,1) z diagonalnymi współczynnikami (NodeGARCH.filter).

Strona "rozmyta" używa wyłącznie działań na obiektach OFNumber (wzory 13-15 artykułu 2018)
i nie korzysta z żadnej funkcji pakietu pyofn.ofgarch poza zamianą wyniku na macierz.
"""
import numpy as np
import pytest

from pyofn import OFNumber, OFSeries
from pyofn.ofcandle import empirical_batch
from pyofn.ofnumber import fpower
from pyofn.ofgarch import NodeCoefs, NodeGARCH, OFCLayout

RTOL = 1e-12
GRIDS = {'rowna': np.linspace(0, 1, 11), 'nierowna': np.array([0, 0.03, 0.2, 0.55, 0.9, 1.0])}


def fuzzy_returns(rng, T, x):
    """Rozmyte zwroty: Empirical OFC z R_ti = 100 (log X_ti - log X_t1)."""
    days = []
    for _ in range(T):
        p = np.cumsum(rng.normal(0, 0.05 * np.exp(rng.normal(0, 0.4)), 120))
        days.append(p - p[0])
    r = empirical_batch(days, {'domain_x': x})
    return OFSeries.from_numpy_3d(r.ofc, x), r.long


def fuzzy_coefs(x):
    """Współczynniki, które są prawdziwymi OFN: zmienne w x i różne na gałęziach."""
    a0 = OFNumber(0.02 + 0.03 * x, 0.05 - 0.02 * x ** 2, domain_x=x)
    a1 = OFNumber(0.05 + 0.04 * x, 0.12 - 0.05 * x, domain_x=x)
    b1 = OFNumber(0.90 - 0.05 * x, 0.80 + 0.06 * np.sin(x), domain_x=x)
    return a0, a1, b1


def ofn_recursion(R, a0, a1, b1, h0):
    """H_t = A0 + A1 * R_{t-1}^2 + B1 * H_{t-1}, wszystko na OFNumber. Zwraca H_0..H_T."""
    H = [h0]
    for r in R:
        H.append(a0 + a1 * (r * r) + b1 * H[-1])
    return OFSeries(H)


@pytest.mark.parametrize('grid', GRIDS)
@pytest.mark.parametrize('coords', ['oriented', 'canonical'])
def test_rekurencja_ofn_rowna_filtrowi_wezlow(grid, coords):
    x = GRIDS[grid]
    R, long = fuzzy_returns(np.random.default_rng(1), 150, x)
    assert 20 < long.sum() < 130                              # obie orientacje obecne
    lay = OFCLayout(x.size, coords, x)
    Y, _ = lay.to_matrix(R)
    R = OFSeries.from_numpy_3d(Y.reshape(-1, 2, x.size), x)   # te same współrzędne po obu stronach
    a0, a1, b1 = fuzzy_coefs(x)
    h0 = a0 / (1 - a1 - b1)
    H = ofn_recursion(R, a0, a1, b1, h0).to_numpy_3d().reshape(len(R) + 1, -1)

    coefs = NodeCoefs.from_ofn(a0, a1, b1)
    h = NodeGARCH(lay).filter(Y, coefs)
    np.testing.assert_allclose(h, H, rtol=RTOL)
    # start inny niż poziom bezwarunkowy
    start = OFNumber(1.0 + x, 2.0 - x, domain_x=x)
    H = ofn_recursion(R, a0, a1, b1, start).to_numpy_3d().reshape(len(R) + 1, -1)
    h = NodeGARCH(lay).filter(Y, coefs, h0=start.to_array('hstack'))
    np.testing.assert_allclose(h, H, rtol=RTOL)


def test_rownanie_obserwacji_i_symulacja():
    """R_t = sqrt(H_t) * eps_t (wzór 13) generowane na OFN; filtr odtwarza ścieżkę H_t."""
    x = GRIDS['rowna']
    rng = np.random.default_rng(2)
    a0, a1, b1 = fuzzy_coefs(x)
    H, R = [a0 / (1 - a1 - b1)], []
    eps = rng.standard_normal((200, 2, x.size))
    for e in eps:
        R.append(fpower(H[-1], 0.5) * OFNumber(e[0], e[1], domain_x=x))
        H.append(a0 + a1 * fpower(R[-1], 2) + b1 * H[-1])
    lay = OFCLayout(x.size, 'oriented', x)
    Y, _ = lay.to_matrix(OFSeries(R))
    h = NodeGARCH(lay).filter(Y, NodeCoefs.from_ofn(a0, a1, b1))
    np.testing.assert_allclose(h, OFSeries(H).to_numpy_3d().reshape(201, -1), rtol=RTOL)
    np.testing.assert_allclose(Y / np.sqrt(h[:-1]), eps.reshape(200, -1), rtol=1e-10, atol=1e-12)


def test_prognoza_wielokrokowa_na_ofn():
    """H_{T+j} = A0 + (A1 + B1) * H_{T+j-1} na OFN == NodeGARCH.forecast."""
    x = GRIDS['nierowna']
    R, _ = fuzzy_returns(np.random.default_rng(3), 60, x)
    a0, a1, b1 = fuzzy_coefs(x)
    f = ofn_recursion(R, a0, a1, b1, a0 / (1 - a1 - b1))[-1]
    exp = [f]
    for _ in range(21):
        exp.append(a0 + (a1 + b1) * exp[-1])
    lay = OFCLayout(x.size, 'oriented', x)
    fc = NodeGARCH(lay).forecast(lay.to_matrix(R)[0], NodeCoefs.from_ofn(a0, a1, b1), 22)
    np.testing.assert_allclose(fc, OFSeries(exp).to_numpy_3d().reshape(22, -1), rtol=RTOL)


def test_wspolrzedne_maja_znaczenie():
    """Kontrola, że test wyżej może się nie udać: przy współczynnikach różnych na gałęziach
    model na postaci kanonicznej to INNY model niż OF-GARCH z artykułu (skierowany)."""
    x = GRIDS['rowna']
    R, long = fuzzy_returns(np.random.default_rng(4), 100, x)
    c = NodeCoefs.from_ofn(*fuzzy_coefs(x))
    n = x.size
    ho = NodeGARCH(OFCLayout(n)).filter(OFCLayout(n).to_matrix(R)[0], c)
    lc = OFCLayout(n, 'canonical')
    hc = NodeGARCH(lc).filter(lc.to_matrix(R)[0], c)
    assert np.max(np.abs(ho / hc - 1)) > 0.05


@pytest.mark.parametrize('driver', ['own', 'pooled'])
def test_lokalnosc(driver):
    """Bodziec własny jest lokalny (jak każde działanie OFN); zdefuzyfikowany nie jest, więc
    nie da się go zapisać arytmetyką OFN (Stwierdzenie 4)."""
    x = GRIDS['rowna']
    R, _ = fuzzy_returns(np.random.default_rng(5), 50, x)
    lay = OFCLayout(x.size)
    Y, _ = lay.to_matrix(R)
    Y2 = Y.copy()
    Y2[10, 3] += 1.0
    m = NodeGARCH(lay, driver=driver)
    c = NodeCoefs.from_ofn(*fuzzy_coefs(x))
    zmienione = np.any(m.filter(Y, c) != m.filter(Y2, c), axis=0)
    if driver == 'own':
        assert zmienione.tolist() == [k == 3 for k in range(lay.d)]
    else:
        assert zmienione.all()