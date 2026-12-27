# -*- coding: utf-8 -*-
"""Testy warstwy korelacji: rekurencja, estymatory, obciążenie `a` na danych bez dynamiki."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pyofn.ofgarch.correlation import (CCC, DCC, CorrFit, dcc_recursion, gauss_logscore,
                                       shrink_corr, standardize, to_corr)

D = 6
RBAR = 0.8 ** np.abs(np.subtract.outer(np.arange(D), np.arange(D)))


def simulate_dcc(a, b, T, rng, burn=200):
    """Niezależna, jawna pętla (nie korzysta z pyofn.ofgarch.simulate)."""
    Q, out = RBAR.copy(), np.empty((T + burn, D))
    for t in range(T + burn):
        s = np.sqrt(np.diag(Q))
        out[t] = np.linalg.cholesky(Q / np.outer(s, s)) @ rng.standard_normal(D)
        Q = (1 - a - b) * RBAR + a * np.outer(out[t], out[t]) + b * Q
    return out[burn:]


@pytest.fixture(scope='module')
def E():
    return standardize(simulate_dcc(0.05, 0.9, 1500, np.random.default_rng(0)), 1.0)[0]


def test_rekurencja_jak_petla(E):
    """Jawna pętla od q_0; łapie m.in. zły warunek początkowy filtra."""
    x, q0 = E[:, :2] * E[:, 1:3], np.array([0.8, 0.3])
    q = dcc_recursion(x, q0, 0.05, 0.9)
    assert q.shape == (len(E) + 1, 2)
    ref = q0
    for t in range(60):
        np.testing.assert_allclose(q[t], ref, rtol=1e-12, atol=1e-14)
        ref = 0.05 * q0 + 0.05 * x[t] + 0.9 * ref


def test_rekurencja_punkt_staly():
    """x = q0 nie rusza rekurencji."""
    q0 = np.array([1.0, 0.3])
    np.testing.assert_allclose(dcc_recursion(np.tile(q0, (50, 1)), q0, 0.05, 0.9),
                               np.tile(q0, (51, 1)), rtol=1e-12)


def test_standaryzacja_i_sciaganie(E):
    y, h = 3 + 2 * E, np.full(E.shape, 4.0)
    Z, mu, sd = standardize(y, h)
    np.testing.assert_allclose(Z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(0), 1)
    np.testing.assert_allclose(standardize(y[:5], h[:5], mu, sd)[0], Z[:5])    # parametry z próby
    R = shrink_corr(E, 0.1)
    np.testing.assert_allclose(np.diag(R), 1)
    assert R[0, 1] == pytest.approx(0.9 * np.corrcoef(E[:, 0], E[:, 1])[0, 1])
    np.testing.assert_allclose(to_corr(5 * R), R)


def test_macierze_korelacji(E):
    f = CorrFit(shrink_corr(E), 0.05, 0.9)
    Q, P = f.q_path(E), f.corr_path(E)
    np.testing.assert_allclose(Q[0], f.Qbar)
    np.testing.assert_allclose(Q[-1], 0.05 * f.Qbar + 0.05 * np.outer(E[-1], E[-1]) + 0.9 * Q[-2])
    assert P.shape == (len(E) + 1, D, D)
    np.testing.assert_allclose(np.einsum('tkk->tk', P), 1, rtol=1e-12)
    assert np.linalg.eigvalsh(P).min() > 0


def test_ccc_i_przypadki_graniczne(E):
    f = CCC().fit(E)
    assert f.a == f.b == 0
    np.testing.assert_allclose(f.corr_path(E)[7], f.Qbar)
    np.testing.assert_allclose(CCC(shrink=1).fit(E).Qbar, np.eye(D), atol=1e-15)
    # a -> 0 w DCC to CCC (gałąź skrótowa w q_path zgodna z pełną rekurencją)
    np.testing.assert_allclose(CorrFit(f.Qbar, 1e-12, 0.9).corr_path(E)[-1], f.Qbar, atol=1e-9)


def test_logscore_jak_scipy(E):
    f = CorrFit(shrink_corr(E), 0.05, 0.9)
    P = f.corr_path(E)[:-1]
    ref = [multivariate_normal(np.full(D, 0.1), P[t]).logpdf(E[t]) for t in range(20)]
    np.testing.assert_allclose(gauss_logscore(E[:20], np.full(D, 0.1), P[:20]), ref, rtol=1e-10)


def test_ccc_bledny_shrink():
    with pytest.raises(ValueError):
        CCC(shrink=2)


def test_cl_dla_pary_to_pelna_wiarygodnosc(E):
    """Dla d = 2 jest jedna para, więc oba estymatory maksymalizują to samo."""
    c, f = (DCC(e).fit(E[:, :2]) for e in ('cl_adjacent', 'full'))
    assert c.objective == pytest.approx(f.objective, rel=1e-8)
    assert c.a == pytest.approx(f.a, abs=1e-3)
    assert c.b == pytest.approx(f.b, abs=5e-3)


@pytest.mark.parametrize('est', ['cl_adjacent', 'full'])
def test_odtwarza_parametry(est):
    rng = np.random.default_rng(1)
    fits = [DCC(est).fit(standardize(simulate_dcc(0.05, 0.9, 1500, rng), 1.0)[0]) for _ in range(8)]
    assert np.mean([f.a for f in fits]) == pytest.approx(0.05, abs=0.012)
    assert np.mean([f.b for f in fits]) == pytest.approx(0.90, abs=0.04)


def test_a_dodatnie_bez_dynamiki(E):
    """
    Dokumentuje obciążenie: po permutacji wierszy dynamiki nie ma, a oszacowane `a` i tak jest
    dodatnie (parametr na brzegu). Dopiero porównanie z tym rozkładem coś mówi o `a` z danych.
    """
    rng = np.random.default_rng(2)
    a = np.array([DCC().fit(E[rng.permutation(len(E))]).a for _ in range(20)])
    print('a po permutacji: średnia', a.mean(), 'maks.', a.max())
    assert np.all(a >= 0) and a.mean() > 1e-3
    assert DCC().fit(E).a > a.max()


def test_dcc_bledne_argumenty():
    with pytest.raises(ValueError):
        DCC('inny')
    with pytest.raises(ValueError):
        DCC().fit(np.random.default_rng(0).normal(size=(50, 1)))