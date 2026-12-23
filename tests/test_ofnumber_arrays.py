# -*- coding: utf-8 -*-
"""Testy scog_array / expected_array oraz importu pod NumPy 2."""
import subprocess
import sys

import numpy as np
import pytest

from pyofn import OFNumber
from pyofn.ofcandle import empirical_batch
from pyofn.ofnumber import scog_array, expected_array


def random_ofns(rng, n, dim):
    F = np.sort(rng.normal(0, 1, (n, dim)), axis=1)
    G = F[:, -1:] + np.sort(rng.exponential(1, (n, dim)), axis=1)[:, ::-1]
    swap = rng.random(n) < 0.5                       # połowa o orientacji ujemnej
    F[swap], G[swap] = G[swap].copy(), F[swap].copy()
    F[0] = G[0] = 3.0                                # liczba stała → f[0]
    F[1] = G[1] = np.linspace(0, 1, dim)             # f == g, niestała → scog: None
    F[2] = G[2] + 0.0
    F[2, 0] -= 1.0                                   # f == g poza jednym węzłem
    return F, G


@pytest.mark.parametrize('alpha', [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize('dim', [2, 11, 21])
@pytest.mark.parametrize('uniform', [True, False])
def test_scog_array_wiersz_po_wierszu(alpha, dim, uniform):
    rng = np.random.default_rng(dim + int(10 * alpha))
    x = np.linspace(0, 1, dim) if uniform else np.sort(np.r_[0, rng.random(dim - 2), 1])
    F, G = random_ofns(rng, 60, dim)
    v = scog_array(F, G, x, alpha=alpha)
    e = expected_array(F, G, x)
    assert v.shape == e.shape == (60,)
    for i in range(60):
        o = OFNumber(F[i], G[i], domain_x=x)
        ref = o.defuzzy('scog', args=(alpha,))
        if ref is None:
            assert np.isnan(v[i])
        else:
            assert v[i] == pytest.approx(ref, rel=1e-13, abs=1e-13)
        assert e[i] == pytest.approx(o.defuzzy('expected'), rel=1e-13, abs=1e-13)


def test_scog_array_ksztalty_i_ofc():
    rng = np.random.default_rng(1)
    days = [100 + np.cumsum(rng.normal(0, 0.1, 200)) for _ in range(10)]
    r = empirical_batch(days)
    v = scog_array(r.ofc[:, 0], r.ofc[:, 1], r.domain_x)
    v3 = scog_array(r.ofc[:, 0].reshape(2, 5, -1), r.ofc[:, 1].reshape(2, 5, -1), r.domain_x)
    np.testing.assert_array_equal(v3.ravel(), v)
    with pytest.raises(ValueError):
        scog_array(r.ofc[:, 0], r.ofc[:, 1, :5])


def test_import_bez_ostrzezen_numpy_core():
    code = 'import warnings; warnings.simplefilter("error", DeprecationWarning); import pyofn'
    subprocess.run([sys.executable, '-c', code], check=True)