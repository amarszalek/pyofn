# -*- coding: utf-8 -*-
"""Testy rzutu na OFN monotoniczne i silnika symulacji."""
import numpy as np
import pytest
from scipy.optimize import minimize

from pyofn.ofcandle import empirical_batch
from pyofn.ofgarch import NodeCoefs, NodeGARCH
from pyofn.ofgarch.correlation import CorrFit, standardize, to_corr
from pyofn.ofgarch.simulate import project_monotone, simulate_paths, whiten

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


# -- silnik -----------------------------------------------------------------
P0 = 0.7 ** np.abs(np.subtract.outer(np.arange(2 * N), np.arange(2 * N)))
C = NodeCoefs(np.linspace(0.1, 0.2, 2 * N), np.full(2 * N, 0.08), np.full(2 * N, 0.85))
MU = np.r_[np.linspace(-0.8, -0.1, N), np.linspace(0.8, 0.1, N)]
SD = np.sqrt(1 - MU ** 2)


def test_pierwszy_krok_ma_zadane_momenty():
    h1 = np.linspace(1, 3, 2 * N)
    Q1 = 2.5 * P0                                            # Q nie musi mieć jedynek na przekątnej
    y = simulate_paths(C, CorrFit(P0), MU, SD, h1, Q1, 1, 200000, np.random.default_rng(3))[:, 0]
    np.testing.assert_allclose(y.mean(0), np.sqrt(h1) * MU, atol=0.02)
    np.testing.assert_allclose(np.corrcoef(y, rowvar=False), P0, atol=0.01)
    np.testing.assert_allclose((y ** 2).mean(0), h1, rtol=0.02)


@pytest.mark.parametrize('driver', ['own', 'pooled'])
def test_drugi_moment_jak_prognoza_analityczna(driver):
    """E y^2 po s krokach = rekurencja prognozy, dla obu bodźców i z DCC."""
    h1 = 2 * C.m
    y = simulate_paths(C, CorrFit(P0, 0.05, 0.9), MU, SD, h1, P0, 6, 60000,
                       np.random.default_rng(4), driver)
    H = h1
    for s in range(6):
        np.testing.assert_allclose((y[:, s] ** 2).mean(0), H, rtol=0.04)
        u = H if driver == 'own' else C.m * (H / C.m).mean()
        H = C.omega + C.alpha * u + C.beta * H


def test_bootstrap_ccc_odtwarza_wiersze_reszt():
    """Przy stałej korelacji wybielanie się znosi: próbka to przeskalowany dzień z próby."""
    E = np.random.default_rng(5).standard_t(5, size=(300, 2 * N))
    z = whiten(E, np.broadcast_to(P0, (300, 2 * N, 2 * N)))
    y = simulate_paths(C, CorrFit(P0), MU, SD, C.m, P0, 1, 50, np.random.default_rng(6), z_pool=z)[:, 0]
    back = (y / np.sqrt(C.m) - MU) / SD
    dist = np.abs(back[:, None] - E[None]).max(2).min(1)
    assert dist.max() < 1e-9


def test_whiten():
    rng = np.random.default_rng(7)
    P = to_corr(np.array([P0 + 0.3 * np.outer(v, v) for v in rng.normal(size=(20, 2 * N))]))
    z = rng.normal(size=(20, 2 * N))
    E = np.einsum('tkl,tl->tk', np.linalg.cholesky(P), z)
    np.testing.assert_allclose(whiten(E, P), z, atol=1e-10)


@pytest.mark.parametrize('driver', ['own', 'pooled'])
def test_filtr_odwraca_symulacje(driver):
    """Z wylosowanych ścieżek filtr h, q_path i whiten odzyskują dokładnie użyte innowacje."""
    pool = np.random.default_rng(8).normal(size=(40, 2 * N))
    corr = CorrFit(P0, 0.05, 0.9)
    Y = simulate_paths(C, corr, MU, SD, C.m, P0, 60, 3, np.random.default_rng(9), driver, pool)
    for y in Y:
        h = NodeGARCH(param='crisp', driver=driver).filter(y, C)[:-1]
        E = standardize(y, h, MU, SD)[0]
        z = whiten(E, corr.corr_path(E)[:-1])
        dist = np.abs(z[:, None] - pool[None]).max(2).min(1)
        assert dist.max() < 1e-8