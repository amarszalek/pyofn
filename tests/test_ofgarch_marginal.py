# -*- coding: utf-8 -*-
"""Testy NodeGARCH: zgodność z pakietem arch, gradienty, estymacja, wnioskowanie, prognozy."""
import numpy as np
import pytest
from scipy.special import expit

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


# -- pakiet arch ------------------------------------------------------------
def test_jeden_wezel_loglik_jak_arch():
    arch = pytest.importorskip('arch')
    rng = np.random.default_rng(1)
    c = NodeCoefs(0.05, 0.08, 0.9)
    r = simulate(c, 1500, rng, np.eye(1))[:, 0]
    am = arch.arch_model(r, mean='Zero', vol='GARCH', p=1, q=1, rescale=False)
    m1 = NodeGARCH(param='crisp')
    for om, a, b in [(0.05, 0.08, 0.9), (0.2, 0.2, 0.6), (0.01, 0.03, 0.965)]:
        ref = am.fix([om, a, b])
        # arch startuje z h_0 = omega + (alpha + beta) * backcast
        h0 = om + (a + b) * am.volatility.backcast(r)
        cc = NodeCoefs(om, a, b)
        assert m1.loglik(r, cc, h0=h0) == pytest.approx(ref.loglikelihood, rel=1e-12)
        np.testing.assert_allclose(m1.filter(r, cc, h0=h0)[:-1, 0],
                                   ref.conditional_volatility ** 2, rtol=1e-10)


def test_jeden_wezel_estymacja_jak_arch():
    """Bez celowania w wariancję: te same oceny (różni się tylko h_0)."""
    arch = pytest.importorskip('arch')
    r = simulate(NodeCoefs(0.1, 0.1, 0.85), 3000, np.random.default_rng(2), np.eye(1))[:, 0]
    ref = arch.arch_model(r, mean='Zero', vol='GARCH', rescale=False).fit(disp='off')
    f = NodeGARCH(param='crisp', variance_targeting=False).fit(r)
    c = f.coefs
    est = np.array([c.omega[0], c.alpha[0], c.beta[0]])
    assert np.all(np.abs(est - ref.params.to_numpy()) < 0.1 * ref.std_err.to_numpy())
    # metoda delta: (logit rho, logit pi, log m) -> (alpha, beta)
    rho, pi = c.rho[0], c.pi[0]
    D = np.array([[pi * rho * (1 - rho), rho * pi * (1 - pi), 0],
                  [(1 - pi) * rho * (1 - rho), -rho * pi * (1 - pi), 0]])
    se = np.sqrt(np.diag(D @ f.cov() @ D.T))
    np.testing.assert_allclose(se, ref.std_err.to_numpy()[1:], rtol=0.1)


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


# -- estymacja --------------------------------------------------------------
@pytest.mark.parametrize('driver', ['own', 'pooled'])
@pytest.mark.parametrize('vt', [True, False])
def test_zagniezdzenie_modeli(y, driver, vt):
    """crisp w functional w pointwise: log-wiarygodność nie może maleć."""
    ll = []
    for param, deg in (('crisp', 0), ('functional', 0), ('functional', 2), ('functional', 4), ('pointwise', 0)):
        f = NodeGARCH(LAY, param, deg, driver=driver, variance_targeting=vt).fit(y)
        assert f.converged
        ll.append(f.loglik())
    assert np.all(np.diff(ll) >= -1e-3)
    assert ll[3] == pytest.approx(ll[4], abs=1e-2)           # deg = n - 1 to ta sama klasa
    if not vt:
        assert ll[0] >= NodeGARCH(LAY, 'crisp', driver=driver).fit(y).loglik()


def test_punktowy_to_osobne_dopasowania(y):
    f = NodeGARCH(LAY, 'pointwise').fit(y)
    for k in (0, 7):
        g = NodeGARCH(param='crisp').fit(y[:, k])
        assert f.coefs.alpha[k] == pytest.approx(g.coefs.alpha[0], rel=1e-5)
        assert f.coefs.beta[k] == pytest.approx(g.coefs.beta[0], rel=1e-5)


@pytest.mark.parametrize('vt', [True, False])
def test_rownowaznosc_skali(y, vt):
    """y -> s*y zmienia tylko omega (przez s^2); alpha, beta i błędy bez zmian."""
    a = NodeGARCH(LAY, variance_targeting=vt).fit(y)
    b = NodeGARCH(LAY, variance_targeting=vt).fit(0.01 * y)
    np.testing.assert_allclose(b.coefs.alpha, a.coefs.alpha, rtol=1e-3)
    np.testing.assert_allclose(b.coefs.omega, 1e-4 * a.coefs.omega, rtol=1e-3)
    np.testing.assert_allclose(b.se()[:12], a.se()[:12], rtol=1e-2)


# -- wnioskowanie -----------------------------------------------------------
def test_pokrycie_przedzialow():
    """Mała wersja recovery.py: węzły silnie zależne, znane parametry. Sprawdza też, że błędy
    naiwne zawodzą (gdyby nie zawodziły, test nie odróżniałby kanapki od wersji naiwnej)."""
    rng = np.random.default_rng(4)
    c, L, R = FUN1.coefs(THETA, M), corr_chol(10), 100
    hit = {'sandwich': [], 'naive': []}
    est = []
    for _ in range(R):
        f = FUN1.fit(simulate(c, 1000, rng, L), starts=[(2.0, -2.0)])
        est.append(f.params)
        for k in hit:
            hit[k].append(np.abs(f.params - THETA) <= 1.96 * f.se(k))
    s, n = np.mean(hit['sandwich'], 0), np.mean(hit['naive'], 0)
    print('sandwich', s, 'naive', n)
    assert 0.89 <= s[4:].mean() <= 0.99                      # logit pi
    assert 0.88 <= s[:4].mean() <= 0.99                      # logit rho
    assert n[[4, 6]].mean() < 0.80                           # wyrazy wolne logit pi
    np.testing.assert_allclose(np.median(est, 0)[4:], THETA[4:], atol=0.15)


def test_kanapka_uwzglednia_blad_m(y):
    """Przy celowaniu w wariancję błąd m zwiększa niepewność trwałości, a wynik jest bliski
    wspólnej estymacji m (bez celowania)."""
    f = NodeGARCH(LAY, 'crisp').fit(y)
    g = NodeGARCH(LAY, 'crisp', variance_targeting=False).fit(y)
    assert f.se('sandwich')[0] > f.se('plugin')[0]
    assert g.se()[0] == pytest.approx(f.se('sandwich')[0], rel=0.25)
    with pytest.raises(ValueError):
        f.cov('inne')


def test_wald(y):
    f = FUN1.fit(y)
    R = np.eye(8)[[5]]
    w = f.wald(R, [0.1])
    assert w['W'] == pytest.approx(((f.params[5] - 0.1) / f.se()[5]) ** 2)
    assert f.wald(np.eye(8), f.params)['p'] == pytest.approx(1)
    # niezmienniczość względem zapisu hipotezy
    R = np.eye(8)[[1, 3]]
    A = np.array([[1.0, 2.0], [0.0, -3.0]])
    assert f.wald(A @ R)['W'] == pytest.approx(f.wald(R)['W'])
    g = NodeGARCH(LAY, deg=1, variance_targeting=False).fit(y)
    assert g.wald(R)['W'] == pytest.approx(g.wald(np.eye(18)[[1, 3]])['W'])
    with pytest.raises(ValueError):
        f.wald(np.ones((2, 8)))


def test_przedzial_profilowy(y):
    f = FUN1.fit(y)
    lo, hi = f.interval(('rho', 2), method='profile')
    assert 0 < lo < f.coefs.rho[2] < hi <= 1
    # na końcach spadek celu równa się lambda * chi2
    a, _ = f._direction(('rho', 2))
    lam = (a @ f.cov() @ a) / (a @ f._bread() @ a)
    logit = np.log(lo / (1 - lo))
    assert 2 * (f.loglik() - f.profile_loglik(('rho', 2), logit)) == pytest.approx(3.8415 * lam, rel=1e-2)
    # dla dobrze identyfikowanego kierunku profil jest bliski przedziałowi Walda
    p, w = f.interval(5, method='profile'), f.interval(5)
    np.testing.assert_allclose(p, w, atol=0.35 * (w[1] - w[0]))


# -- prognozy i API ---------------------------------------------------------
@pytest.mark.parametrize('driver', ['own', 'pooled'])
def test_prognoza_zgodna_z_filtrem(y, driver):
    """Prognoza 2 kroki naprzód = filtr na próbie przedłużonej o y^2 = h (E_t u = E_t h)."""
    mod = NodeGARCH(LAY, driver=driver)
    c = FUN1.coefs(THETA, M)
    P = mod.forecast_path(y, c, 300)
    h = mod.filter(y, c)
    np.testing.assert_allclose(P[:, 0], h[1:])
    np.testing.assert_allclose(P[-1], mod.forecast(y, c, 300))
    y2 = np.vstack([y, np.sqrt(h[-1])])
    np.testing.assert_allclose(P[-1, 1], mod.filter(y2, c)[-1], rtol=1e-12)
    if driver == 'own':
        np.testing.assert_allclose(P[-1, -1], c.m, rtol=1e-6)  # powrót do średniej


def test_api_i_bledy(y):
    f = FUN1.fit(y)
    assert len(f.names) == f.params.size == 8
    assert 'logit rho[f,P0]' in f.summary() and 'naive' in f.summary('naive')
    a0, a1, b1 = f.coefs.to_ofn(LAY)
    np.testing.assert_allclose(NodeCoefs.from_ofn(a0, a1, b1).alpha, f.coefs.alpha)
    np.testing.assert_allclose(f.coefs.m, f.m, rtol=1e-10)
    np.testing.assert_allclose(f.coefs.rho[:5], expit(f._prob.B[:5] @ f.params[:4]))
    g = NodeGARCH(LAY, variance_targeting=False).fit(y)
    assert len(g.names) == g.params.size == 22
    for kw in (dict(param='x'), dict(driver='x'), dict(basis='x'), dict(deg=5)):
        with pytest.raises(ValueError):
            NodeGARCH(LAY, **kw)
    bad = y.copy()
    bad[3, 3] = np.nan
    with pytest.raises(ValueError):
        FUN1.fit(bad)
    zero = y.copy()
    zero[:, 1] = 0
    with pytest.raises(ValueError, match='zero'):
        FUN1.fit(zero)
    with pytest.raises(ValueError):
        NodeCoefs(0.0, 0.1, 0.8)