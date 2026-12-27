# -*- coding: utf-8 -*-
"""Testy fasady OFGARCH: prognozy, próbki, przedziały, ponowna estymacja z symulacji."""
import numpy as np
import pytest

from pyofn.ofcandle import empirical_batch
from pyofn.ofgarch import DCC, OFGARCH, NodeGARCH, OFCLayout
from pyofn.ofgarch.correlation import to_corr
from pyofn.ofmodels import OFSeries

N = 5


@pytest.fixture(scope='module')
def ofc():
    """Prawdziwe Empirical OFC z tików: GARCH-owa skala dnia + dryf dnia."""
    rng = np.random.default_rng(0)
    T, h, r = 700, 1.0, 0.0
    days = []
    for _ in range(T):
        h = 0.05 + 0.10 * r ** 2 + 0.85 * h
        p = np.cumsum(rng.standard_normal(100)) / 10 + 0.5 * rng.standard_normal() * np.linspace(0, 1, 100)
        p = np.sqrt(h) * np.r_[0, p]
        r = p[-1]
        days.append(p)
    return empirical_batch(days, {'wtype': 'clear', 'param_c': 'std', 'dim': N})


@pytest.fixture(scope='module')
def fit(ofc):
    return OFGARCH(corr=DCC(), deg=1).fit(ofc.ofc, ofc.long)


# -- wejście i układy -------------------------------------------------------
def test_wejscie_ofseries_i_tablica(ofc, fit):
    g = OFGARCH(corr=DCC(), deg=1).fit(OFSeries.from_numpy_3d(ofc.ofc, ofc.domain_x), ofc.long)
    np.testing.assert_allclose(g.forecast(3).H, fit.forecast(3).H)
    assert fit.layout.coords == 'canonical'


def test_uklad_skierowany_tylko_H(ofc):
    f = OFGARCH(corr=None, deg=1).fit(ofc.ofc, ofc.long)
    assert f.layout.coords == 'oriented'
    fc = f.forecast(4)
    assert fc.defuzzify().shape == (4,) and fc.Q1 is None
    lay = OFCLayout(N, 'oriented')
    ref = NodeGARCH(lay, deg=1).fit(lay.to_matrix(ofc.ofc, ofc.long)[0])
    np.testing.assert_allclose(fc.H, ref.forecast(4))
    with pytest.raises(ValueError, match='canonical'):
        OFGARCH(lay)


# -- prognozy ---------------------------------------------------------------
def test_H_i_defuzyfikacja(fit):
    fc = fit.forecast(5)
    np.testing.assert_allclose(fc.H, fit.marginal.forecast(5))
    np.testing.assert_allclose(fc.defuzzify('scog', alpha=0.3), fit.layout.defuzzify(fc.H, 0.3))
    with pytest.raises(ValueError):
        fc.defuzzify('inna')


def test_rolling_bez_podgladania(ofc, fit):
    """Prognoza z początku t = prognoza z szeregu uciętego w t; późniejsze dane nie wpływają."""
    fcs = list(fit.rolling(3, ofc.ofc, ofc.long, start=690))
    assert len(fcs) == 11
    a, b = fcs[4], fit.forecast(3, ofc.ofc[:694], ofc.long[:694])
    np.testing.assert_allclose(a.H, b.H, rtol=1e-12)
    np.testing.assert_allclose(a.Q1, b.Q1, rtol=1e-10)
    np.testing.assert_allclose(fcs[-1].H, fit.forecast(3).H)
    for kw in (dict(h=0), dict(start=0), dict(start=701)):
        with pytest.raises(ValueError):
            list(fit.rolling(**kw))


def test_stan_korelacji_uwzglednia_ostatni_dzien(fit):
    """Q1 to krok rekurencji po ostatniej obserwacji (łapie przesunięcie o jeden dzień)."""
    c = fit.corr
    h, Q = fit.states(fit.marginal.y)
    e = (fit.marginal.y[-1] / np.sqrt(h[-2]) - fit.mu) / fit.sd
    ref = (1 - c.a - c.b) * c.Qbar + c.a * np.outer(e, e) + c.b * Q[-2]
    assert c.a > 0
    np.testing.assert_allclose(fit.forecast(1).Q1, ref, rtol=1e-10, atol=1e-12)


def test_reszty_odtwarzaja_dane(fit):
    """y_t = sqrt(h_t) (mu + sd L_t z_t): z, z których losuje symulator, pasują do dni próby."""
    y = fit.marginal.y
    h, Q = fit.states(y)
    E = np.einsum('tkl,tl->tk', np.linalg.cholesky(to_corr(Q[:-1])), fit.z)
    np.testing.assert_allclose(np.sqrt(h[:-1]) * (fit.mu + fit.sd * E), y, atol=1e-10)