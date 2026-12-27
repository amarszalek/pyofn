# -*- coding: utf-8 -*-
"""Testy warstwy korelacji: rekurencja, estymatory, obciążenie `a` na danych bez dynamiki."""
import numpy as np
import pytest

from pyofn.ofgarch.correlation import dcc_recursion, shrink_corr, standardize, to_corr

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