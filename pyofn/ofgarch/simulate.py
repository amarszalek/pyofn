# -*- coding: utf-8 -*-
"""
Symulacja z modelu F-OF-GARCH(-CCC/DCC) i rzut na OFN monotoniczne (układ kanoniczny).

    y_s = sqrt(h_s) * (mu + sd * L_s z_s),   L_s L_s' = P_s
  innowacje z:  'bootstrap' - losowane całe wiersze z_t = L_t^{-1} E_t z próby uczącej
                              (filtrowana symulacja historyczna),
                'gauss'     - N(0, I).
"""
from __future__ import annotations

import numpy as np
from .correlation import to_corr

INNOVATIONS = ('bootstrap', 'gauss')

def project_monotone(Y, chunk=20000):
    """
    Rzut (najmniejsze kwadraty, równe wagi węzłów) wierszy [f | g] na zbiór
    f(x_0) <= ... <= f(x_{n-1}) <= g(x_{n-1}) <= ... <= g(x_0), czyli regresja izotoniczna
    na łańcuchu 2n węzłów. Wiersze już monotoniczne zostają bez zmian.
    """
    Y = np.asarray(Y, dtype=float)
    n = Y.shape[-1] // 2
    X = Y.reshape(-1, 2 * n).copy()
    X[:, n:] = X[:, n:][:, ::-1].copy()
    bad = np.flatnonzero((np.diff(X, axis=1) < 0).any(1))
    m = 2 * n
    i = np.arange(m)
    length = np.maximum(i[None, :] - i[:, None] + 1, 1)             # długość bloku j..k
    for s in range(0, bad.size, chunk):
        idx = bad[s:s + chunk]
        c = np.concatenate([np.zeros((idx.size, 1)), np.cumsum(X[idx], axis=1)], axis=1)
        M = (c[:, None, 1:] - c[:, :-1, None]) / length             # średnia x_j..x_k
        M[:, i[:, None] > i[None, :]] = np.inf                      # k < j: brak bloku
        A = np.minimum.accumulate(M[:, :, ::-1], axis=2)[:, :, ::-1]  # min po k >= i
        A[:, i[:, None] > i[None, :]] = -np.inf
        X[idx] = np.maximum.accumulate(A.max(1), axis=1)            # max po j <= i
    X[:, n:] = X[:, n:][:, ::-1].copy()
    return X.reshape(Y.shape)


def whiten(E, P):
    """z_t = L_t^{-1} E_t; P (T, d, d)."""
    return np.linalg.solve(np.linalg.cholesky(P), E[..., None])[..., 0]


def simulate_paths(coefs, corr, mu, sd, h1, Q1, steps, n, rng, driver='own', z_pool=None):
    """
    n ścieżek długości `steps` startujących ze stanu (h1, Q1) = prognozy na pierwszy krok.
    z_pool : (T, d) wybielone reszty do losowania; None -> innowacje N(0, I).
    Zwraca (n, steps, d) bez rzutu: rekurencja dostaje y z modelu, dzięki czemu
    E y^2 zgadza się z prognozą analityczną; rzut stosuje się do wyniku.
    """
    d = coefs.omega.size
    h = np.broadcast_to(h1, (n, d))
    Q = np.asarray(Q1)                                  # (d, d) wspólne, potem (n, d, d)
    L = np.linalg.cholesky(to_corr(Q))
    out = np.empty((n, steps, d))
    for s in range(steps):
        z = rng.standard_normal((n, d)) if z_pool is None \
            else z_pool[rng.integers(z_pool.shape[0], size=n)]
        E = z @ L.T if L.ndim == 2 else np.einsum('nkl,nl->nk', L, z)
        y = np.sqrt(h) * (mu + sd * E)
        out[:, s] = y
        if s + 1 == steps:
            break
        u = y ** 2
        if driver == 'pooled':
            u = coefs.m * (u / coefs.m).mean(1, keepdims=True)
        h = coefs.omega + coefs.alpha * u + coefs.beta * h
        if corr.a > 0:
            Q = ((1 - corr.a - corr.b) * corr.Qbar + corr.a * E[:, :, None] * E[:, None, :]
                 + corr.b * Q)
            L = np.linalg.cholesky(to_corr(Q))
    return out