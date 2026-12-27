# -*- coding: utf-8 -*-
"""Testy rzutu na OFN monotoniczne i silnika symulacji."""
import numpy as np
from scipy.optimize import minimize

from pyofn.ofcandle import empirical_batch
from pyofn.ofgarch.simulate import project_monotone

N = 4


def chain(Y):
    return np.concatenate([Y[..., :N], Y[..., N:][..., ::-1]], axis=-1)


# -- rzut -------------------------------------------------------------------
def test_rzut_wlasnosci():
    Y = np.random.default_rng(0).normal(size=(500, 2 * N))
    P = project_monotone(Y, chunk=64)
    assert np.all(np.diff(chain(P), axis=1) >= 0)
    np.testing.assert_allclose(project_monotone(P), P, atol=1e-12)          # idempotentny
    np.testing.assert_allclose(P.mean(1), Y.mean(1), atol=1e-12)            # zachowuje średnią
    np.testing.assert_allclose(project_monotone(Y.reshape(50, 10, -1)).reshape(500, -1), P, atol=1e-12)


def test_rzut_nie_rusza_monotonicznych():
    X = np.sort(np.random.default_rng(1).normal(size=(50, 2 * N)), axis=1)
    Y = np.hstack([X[:, :N], X[:, N:][:, ::-1]])
    assert np.array_equal(project_monotone(Y), Y)


def test_rzut_najblizszy():
    """Niezależna droga: zadanie najmniejszych kwadratów z ograniczeniami (SLSQP)."""
    A = np.diff(np.eye(2 * N), axis=0)
    for y in np.random.default_rng(2).normal(size=(10, 2 * N)):
        x = chain(y)
        r = minimize(lambda p: ((p - x) ** 2).sum(), np.sort(x), jac=lambda p: 2 * (p - x),
                     constraints=dict(type='ineq', fun=lambda p: A @ p, jac=lambda p: A),
                     method='SLSQP', options=dict(ftol=1e-14))
        np.testing.assert_allclose(chain(project_monotone(y)), r.x, atol=1e-5)


def test_rzut_nie_rusza_empirical_ofc():
    """Empirical OFC z tików w układzie kanonicznym spełniają warunek monotoniczności."""
    rng = np.random.default_rng(3)
    days = [np.cumsum(rng.standard_normal(rng.integers(2, 200))) for _ in range(200)]
    ofc = empirical_batch(days, {'wtype': 'clear', 'dim': 11}, coords='canonical').ofc
    Y = ofc.reshape(200, -1)
    np.testing.assert_allclose(project_monotone(Y), Y, atol=1e-12)