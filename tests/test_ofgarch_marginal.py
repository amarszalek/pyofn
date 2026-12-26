# -*- coding: utf-8 -*-
"""Testy NodeGARCH: zgodność z pakietem arch, gradienty, estymacja, wnioskowanie, prognozy."""
import numpy as np
import pytest

from pyofn.ofgarch import NodeCoefs, NodeGARCH, OFCLayout


def corr_chol(d, r=0.95):
    """Korelacja węzłów r^|k-l| w obrębie gałęzi, gałęzie niezależne."""
    n = d // 2
    P = r ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.linalg.cholesky(np.kron(np.eye(2), P))


def simulate(c, T, rng, L, burn=300):
    e = rng.standard_normal((T + burn, c.omega.size)) @ L.T
    y, h = np.empty_like(e), c.m.copy()
    for t in range(T + burn):
        y[t] = np.sqrt(h) * e[t]
        h = c.omega + c.alpha * y[t] ** 2 + c.beta * h
    return y[burn:]


THETA = np.array([2.2, 0.2, 2.0, -0.2, -1.6, -0.3, -1.9, 0.2])      # deg = 1: rho ~ 0.9, pi ~ 0.15
LAY = OFCLayout(5)
M = np.r_[np.linspace(4, 1, 5), np.linspace(3, 0.5, 5)]
FUN1 = NodeGARCH(LAY, deg=1)


@pytest.fixture(scope='module')
def y():
    return simulate(FUN1.coefs(THETA, M), 800, np.random.default_rng(0), corr_chol(10))


# -- gradient i hesjan ------------------------------------------------------
@pytest.mark.parametrize('driver', ['own', 'pooled'])
@pytest.mark.parametrize('param', ['pointwise', 'functional', 'crisp'])
def test_gradient_analityczny(y, param, driver):
    from pyofn.ofgarch.marginal import _Problem
    mod = NodeGARCH(LAY, param, deg=2, driver=driver)
    B = mod.basis_matrix()
    q = B.shape[1]
    prob = _Problem(y ** 2, B, driver)
    v = np.r_[np.random.default_rng(3).normal(0, 0.3, 2 * q), np.log(M)]
    v[0] += 1

    def ll(v):                                               # niezależna droga: publiczne loglik
        return mod.loglik(y, mod.coefs(v[:2 * q], np.exp(v[2 * q:])))

    f, g = prob.grad(v, True)
    assert f == pytest.approx(ll(v), rel=1e-12)
    num = np.array([(ll(v + 1e-5 * e) - ll(v - 1e-5 * e)) / 2e-5 for e in np.eye(v.size)])
    np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(prob.node_scores(v, True).sum((0, 1)), g, rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(prob.grad(v, False)[1], g[:2 * q], rtol=1e-12)
    H = prob.hessian(v)
    i, j, s = 0, q, 1e-3
    ei, ej = s * np.eye(v.size)[[i, j]]
    num = (ll(v + ei + ej) - ll(v + ei - ej) - ll(v - ei + ej) + ll(v - ei - ej)) / (4 * s ** 2)
    assert H[i, j] == pytest.approx(num, rel=1e-3, abs=1e-2)