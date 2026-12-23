# -*- coding: utf-8 -*-
"""Testy empirical_batch: zgodność z OFCandle('empirical') i własności konstrukcji."""
import itertools
import time
import zlib

import numpy as np
import pytest

from pyofn.ofcandle import (OFCandle, empirical_batch, days_from_flat,
                            weighted_percentile_interp)


def random_day(rng, n, tick=0.01, trend=None, spread=False):
    """Ścieżka cen na siatce ticka (dużo remisów), wolumen dodatni, opcjonalnie spread."""
    p = 100 + np.cumsum(rng.normal(0, 0.05, n))
    if trend is not None and n > 1:
        p += np.linspace(0, trend, n)
    p = np.round(p / tick) * tick
    v = rng.integers(1, 1000, n).astype(float)
    sp = np.round(rng.uniform(0, 3, n)) * tick if spread else np.zeros(n)
    return {'price': p, 'volume': v, 'spread': sp}


def ofcandle_ref(day, params):
    data = {k: np.array(day[k], dtype=float) for k in ('price', 'volume', 'spread')}
    return OFCandle('empirical', data, dict(params))


GRID = list(itertools.product(
    ['clear', 'volume', 'lt', 'et', ['volume', 'lt']],
    ['mix_average', 'one_average', 'close', 'average'],
    ['none', 'std', 'volatility'],
    [5, 11, 21],
))


@pytest.mark.parametrize('wtype,param_s,param_c,dim', GRID)
def test_zgodnosc_z_ofcandle(wtype, param_s, param_c, dim):
    # ziarno deterministyczne (hash() napisów jest losowany per proces)
    rng = np.random.default_rng(zlib.crc32(repr((wtype, param_s, param_c, dim)).encode()))
    days = []
    for n in (1, 2, 3, 7, 50, 500):
        for trend in (-0.5, 0.5):
            days.append(random_day(rng, n, trend=trend, spread=bool(rng.integers(2))))
    params = {'wtype': wtype, 'param_s': param_s, 'param_c': param_c, 'dim': dim}
    res = empirical_batch(days, params)
    assert res.ofc.shape == (len(days), 2, dim)
    for i, day in enumerate(days):
        ref = ofcandle_ref(day, params)
        np.testing.assert_allclose(res.ofc[i, 0], ref.branch_f.fvalue_y, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res.ofc[i, 1], ref.branch_g.fvalue_y, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res.s[i], ref.param_s, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res.c[i], ref.param_c, rtol=0, atol=1e-12)
        np.testing.assert_allclose(res.ab[i], ref.param_ab, rtol=1e-12, atol=1e-9)
        assert res.long[i] == (day['price'][-1] >= day['price'][0])


def test_zgodnosc_z_ofcandle_niejednorodna_siatka():
    rng = np.random.default_rng(1)
    x = np.array([0.0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0])
    days = [random_day(rng, 300, trend=t) for t in (-1, 1, 0)]
    params = {'wtype': 'volume', 'param_s': 'mix_average', 'param_c': 'std', 'dim': x.size,
              'domain_x': x}
    res = empirical_batch(days, params)
    for i, day in enumerate(days):
        ref = ofcandle_ref(day, params)
        np.testing.assert_allclose(res.ofc[i, 0], ref.branch_f.fvalue_y, atol=1e-12)
        np.testing.assert_allclose(res.ofc[i, 1], ref.branch_g.fvalue_y, atol=1e-12)


def test_tablica_cen_jak_wagi_clear():
    rng = np.random.default_rng(2)
    days = [random_day(rng, 100) for _ in range(5)]
    a = empirical_batch([d['price'] for d in days])
    b = empirical_batch([{'price': d['price']} for d in days], {'wtype': 'count'})
    np.testing.assert_array_equal(a.ofc, b.ofc)

