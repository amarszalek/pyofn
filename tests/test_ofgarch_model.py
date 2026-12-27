# -*- coding: utf-8 -*-
"""Testy fasady OFGARCH: prognozy, próbki, przedziały, ponowna estymacja z symulacji."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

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


# -- próbki i przedziały ----------------------------------------------------
@pytest.mark.parametrize('innov', ['bootstrap', 'gauss'])
def test_probki_monotoniczne_i_powtarzalne(fit, innov):
    fc = fit.forecast(4)
    S = fc.sample(500, seed=1, innov=innov)
    assert S.shape == (500, 4, 2, N)
    X = np.concatenate([S[:, :, 0], S[:, :, 1, ::-1]], axis=-1)
    assert np.all(np.diff(X, axis=-1) >= 0)
    assert np.array_equal(S, fc.sample(500, seed=1, innov=innov))
    # test ma sens tylko wtedy, gdy bez rzutu monotoniczność zawodzi
    R = fc.sample(500, seed=1, innov=innov, project=False)
    assert np.any(np.diff(np.concatenate([R[:, :, 0], R[:, :, 1, ::-1]], axis=-1), axis=-1) < -1e-9)


def test_srednia_y2_zgodna_z_H(fit):
    fc = fit.forecast(10)
    S = fc.sample(40000, seed=2, innov='gauss', project=False).reshape(40000, 10, 2 * N)
    np.testing.assert_allclose((S ** 2).mean(0), fc.H, rtol=0.05)


def test_zakres_jest_liniowy(fit):
    """
    U(0) - L(0) to funkcja liniowa węzłów, więc sama symulacja gaussowska odtwarza przedział
    normalny. Różnicę robi dopiero rozkład innowacji (bootstrap).
    """
    fc = fit.forecast(1)
    k = np.sqrt(fit.mu ** 2 + fit.sd ** 2)
    s = np.sqrt(fc.H[0]) / k
    c = np.zeros(2 * N)
    c[N], c[0] = 1, -1
    w = c * s * fit.sd
    m, v = c @ (s * fit.mu), w @ to_corr(fc.Q1) @ w
    ref = m + norm.ppf([0.05, 0.95]) * np.sqrt(v)
    got = fc.interval('range', 0.9, n=200000, innov='gauss', project=False)[0]
    np.testing.assert_allclose(got, ref, atol=0.02 * (ref[1] - ref[0]))
    boot = fc.interval('range', 0.9, n=50000)[0]
    assert boot[0] > got[0] + 0.05 * (ref[1] - ref[0])       # skośność: dolny koniec wyżej


def test_przedzialy_api(fit):
    fc = fit.forecast(3)
    a, b = fc.interval('range', 0.5), fc.interval('range', 0.95)
    assert a.shape == (3, 2) and np.all(b[:, 0] < a[:, 0]) and np.all(a[:, 1] < b[:, 1])
    mid = fc.interval(lambda F, G, x: (F[..., -1] + G[..., -1]) / 2)     # środek jądra
    assert np.all(mid[:, 0] < mid[:, 1])
    assert np.all(fc.interval('lower')[:, 1] < fc.interval('upper')[:, 1])
    for kw in (dict(level=1.0), dict(innov='x'), dict(functional='x')):
        with pytest.raises(ValueError):
            fc.interval(**kw)


# -- log-gęstość i symulacja ------------------------------------------------
def test_logscore(ofc, fit):
    ls = fit.logscore()
    assert ls.shape == (len(ofc.ofc),)
    np.testing.assert_allclose(fit.logscore(ofc.ofc, ofc.long), ls)
    # niezależnie: gęstość ostatniego dnia z prognozy zrobionej dzień wcześniej
    fc = fit.forecast(1, ofc.ofc[:-1], ofc.long[:-1])
    s = np.sqrt(fc.H[0])
    cov = np.outer(s * fit.sd, s * fit.sd) * to_corr(fc.Q1)
    ref = multivariate_normal(s * fit.mu, cov).logpdf(fit.marginal.y[-1])
    assert ls[-1] == pytest.approx(ref, rel=1e-8)


def test_symulacja_dlugiej_sciezki(fit):
    y = fit.simulate(300, seed=3)
    assert y.shape == (300, 2 * N) and np.array_equal(y, fit.simulate(300, seed=3))
    P = fit.simulate(300, seed=3, project=True)
    assert np.all(np.diff(np.hstack([P[:, :N], P[:, N:][:, ::-1]]), axis=1) >= 0)


def test_bez_korelacji_brak_probek(ofc):
    f = OFGARCH(corr=None, deg=1).fit(ofc.ofc, ofc.long)
    fc = f.forecast(1)
    for call in (fc.sample, fc.interval, f.logscore, lambda: f.simulate(10)):
        with pytest.raises(ValueError, match='korelacji'):
            call()


# -- ponowna estymacja ------------------------------------------------------
def test_symulacja_i_ponowna_estymacja(fit):
    """Dane z dopasowanego modelu -> ten sam model odtwarza parametry (mediana z 8 historii).
    Dynamika korelacji ustawiona na wyraźną: przy a z dopasowania (ok. 0,01) test przeszedłby
    nawet wtedy, gdyby estymator zwracał a = 0."""
    true = replace(fit, corr=replace(fit.corr, a=0.05, b=0.90))
    fits = [OFGARCH(corr=DCC(), deg=1).fit_matrix(true.simulate(3000, seed=s), fit.layout)
            for s in range(8)]
    est = np.median([f.marginal.params for f in fits], axis=0)
    q = fit.marginal.q
    np.testing.assert_allclose(est[:q], fit.marginal.params[:q], atol=0.45)          # logit rho
    np.testing.assert_allclose(est[q:], fit.marginal.params[q:], atol=0.12)          # logit pi
    assert np.median([f.corr.a for f in fits]) == pytest.approx(0.05, abs=0.01)
    assert np.median([f.corr.b for f in fits]) == pytest.approx(0.90, abs=0.015)
    np.testing.assert_allclose(np.mean([f.corr.Qbar for f in fits], axis=0), fit.corr.Qbar, atol=0.05)