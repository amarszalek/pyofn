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