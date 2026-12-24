# -*- coding: utf-8 -*-
"""Testy OFSeries.from_numpy_3d / orientation / to_matrix."""
import numpy as np
import pytest

from pyofn import OFSeries
from pyofn.ofcandle import empirical_batch


@pytest.fixture
def batch():
    rng = np.random.default_rng(0)
    days = [100 + np.cumsum(rng.normal(0, 0.1, int(n))) for n in rng.integers(20, 400, 40)]
    return (empirical_batch(days, coords='oriented'),
            empirical_batch(days, coords='canonical'))


def test_from_numpy_3d_tam_i_z_powrotem(batch):
    o, _ = batch
    x = np.linspace(0, 1, o.ofc.shape[2]) ** 2
    s = OFSeries.from_numpy_3d(o.ofc, x)
    assert len(s) == o.ofc.shape[0]
    np.testing.assert_array_equal(s.to_numpy_3d(), o.ofc)
    np.testing.assert_array_equal(s[0].branch_f.domain_x, x)
    arr = o.ofc.copy()
    s2 = OFSeries.from_numpy_3d(arr)
    arr[0, 0, 0] = -1.0                              # szereg trzyma kopię, nie widok na wejście
    assert s2[0].branch_f.fvalue_y[0] == o.ofc[0, 0, 0]
    with pytest.raises(ValueError):
        OFSeries.from_numpy_3d(o.ofc[:, 0])
    with pytest.raises(ValueError):
        OFSeries.from_numpy_3d(o.ofc, x[:-1])


def test_orientacja_zgodna_z_empirical_batch(batch):
    o, _ = batch
    s = OFSeries.from_numpy_3d(o.ofc)
    expected = np.where(o.long, 1, -1)
    np.testing.assert_array_equal(s.orientation('support'), expected)
    np.testing.assert_array_equal(s.orientation('kernel'), expected)
    # zgodnie z OFNumber.order(proper=True)
    np.testing.assert_array_equal(s.orientation(), [v.order(proper=True) for v in s.values])


def test_to_matrix(batch):
    o, c = batch
    s = OFSeries.from_numpy_3d(o.ofc)
    n, _, dim = o.ofc.shape
    np.testing.assert_array_equal(s.to_matrix('oriented'), o.ofc.reshape(n, 2 * dim))
    np.testing.assert_array_equal(s.to_matrix('canonical'), c.ofc.reshape(n, 2 * dim))
    with pytest.raises(ValueError):
        s.to_matrix('inne')


def test_transform_dalej_dziala(batch):
    o, _ = batch
    s = OFSeries.from_numpy_3d(o.ofc)
    d = s.transform('diff')
    np.testing.assert_allclose(d.to_numpy_3d(), np.diff(o.ofc, axis=0))