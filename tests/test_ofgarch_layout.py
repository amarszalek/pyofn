# -*- coding: utf-8 -*-
"""Testy OFCLayout: zamiana OFSeries <-> macierz, bit orientacji, defuzyfikacja."""
import numpy as np
import pytest

from pyofn import OFSeries
from pyofn.ofcandle import empirical_batch
from pyofn.ofgarch import OFCLayout


@pytest.fixture
def batches():
    rng = np.random.default_rng(0)
    days = [np.cumsum(rng.normal(0, 0.1, int(n))) for n in rng.integers(20, 300, 40)]
    x = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    prm = {'domain_x': x}
    return empirical_batch(days, prm), empirical_batch(days, prm, coords='canonical')


@pytest.mark.parametrize('coords', ['oriented', 'canonical'])
@pytest.mark.parametrize('bit', [True, False])
def test_tam_i_z_powrotem(batches, coords, bit):
    o, c = batches
    lay = OFCLayout(5, coords, o.domain_x)
    s = OFSeries.from_numpy_3d(o.ofc, o.domain_x)
    Y, long = lay.to_matrix(s, o.long if bit else None)
    assert Y.shape == (40, lay.d)
    np.testing.assert_array_equal(long, o.long)
    np.testing.assert_array_equal(Y, (o if coords == 'oriented' else c).ofc.reshape(40, -1))
    np.testing.assert_array_equal(Y, s.to_matrix(coords))
    np.testing.assert_array_equal(lay.to_matrix(o.ofc)[0], Y)
    back = lay.to_series(Y, long)
    np.testing.assert_array_equal(back.to_numpy_3d(), o.ofc)
    np.testing.assert_array_equal(back[0].branch_g.domain_x, o.domain_x)
    assert OFCLayout.from_series(s, coords) == lay


def test_wejscie_kanoniczne_z_bitem_jest_odrzucane(batches):
    """Podanie danych już kanonicznych z bitem short zamieniłoby gałęzie po raz drugi."""
    _, c = batches
    with pytest.raises(ValueError, match='sprzeczny'):
        OFCLayout(5, 'canonical', c.domain_x).to_matrix(c.ofc, c.long)


def test_swieca_zdegenerowana_zachowuje_podany_bit():
    arr = np.ones((2, 2, 3))
    lay = OFCLayout(3, 'canonical')
    assert lay.to_matrix(arr)[1].tolist() == [True, True]
    assert lay.to_matrix(arr, [False, True])[1].tolist() == [False, True]


def test_defuzzify_jak_ofnumber(batches):
    o, _ = batches
    lay = OFCLayout(5, 'oriented', o.domain_x)
    s = OFSeries.from_numpy_3d(o.ofc, o.domain_x)
    Y, _ = lay.to_matrix(s)
    np.testing.assert_allclose(lay.defuzzify(Y), s.defuzzy('scog', (0.5,)), rtol=1e-12)
    np.testing.assert_array_equal(lay.defuzzify(Y.reshape(8, 5, -1)).ravel(), lay.defuzzify(Y))


def test_bledy(batches):
    o, _ = batches
    for kw in (dict(coords='inne'), dict(domain_x=[0, 0.5]), dict(domain_x=[0, 0.5, 0.4]),
               dict(domain_x=[0, 0.5, 1.2])):
        with pytest.raises(ValueError):
            OFCLayout(3, **kw)
    with pytest.raises(ValueError):                          # inna siatka
        OFCLayout(5).to_matrix(OFSeries.from_numpy_3d(o.ofc, o.domain_x))
    with pytest.raises(ValueError):
        OFCLayout(4).to_matrix(o.ofc)
    with pytest.raises(ValueError):
        OFCLayout(5).to_matrix(o.ofc, np.ones(3))