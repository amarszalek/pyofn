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


def test_kwantyle_niezalezne_od_kolejnosci_remisow():
    """Te same pary (cena, waga) w innej kolejności → te same kwantyle (przed poprawką: nie)."""
    rng = np.random.default_rng(0)
    x = np.round(100 + np.cumsum(rng.normal(0, 0.05, 400)), 1)
    w = rng.integers(1, 500, 400).astype(float)
    lv = np.linspace(0, 1, 11)
    a = weighted_percentile_interp(x, w, lv)
    for _ in range(5):
        p = rng.permutation(x.size)
        np.testing.assert_array_equal(weighted_percentile_interp(x[p], w[p], lv), a)


def test_kwantyle_rowne_wagi_bez_zmian():
    """Przy równych wagach poprawione sortowanie daje to samo co dawny np.argsort."""
    rng = np.random.default_rng(3)
    x = np.round(rng.normal(0, 1, 1000), 1)
    w = np.ones_like(x)
    lv = np.linspace(0, 1, 21)
    o = np.argsort(x)
    cq = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    np.testing.assert_array_equal(weighted_percentile_interp(x, w, lv), np.interp(lv, cq, x[o]))


@pytest.mark.parametrize('param_c', ['none', 'std', 'iqr'])
@pytest.mark.parametrize('wtype', ['clear', 'volume'])
def test_wlasnosci_postaci_kanonicznej(param_c, wtype):
    rng = np.random.default_rng(4)
    days = [random_day(rng, n, trend=t) for n in (5, 80, 400) for t in (-1, 1)]
    res = empirical_batch(days, {'wtype': wtype, 'param_c': param_c}, coords='canonical')
    f, g = res.ofc[:, 0], res.ofc[:, 1]
    assert np.all(np.diff(f, axis=1) >= -1e-12), 'f niemalejąca'
    assert np.all(np.diff(g, axis=1) <= 1e-12), 'g nierosnąca'
    np.testing.assert_array_equal(f[:, -1], res.s[:, 0])
    np.testing.assert_array_equal(g[:, -1], res.s[:, 1])
    assert np.all(res.s[:, 0] <= res.s[:, 1])
    lo = np.array([d['price'].min() for d in days])
    hi = np.array([d['price'].max() for d in days])
    # nośnik: f(0) = min - C1, g(0) = max + C2 (poziom 0 leży poniżej pierwszego punktu CDF)
    np.testing.assert_allclose(f[:, 0], lo - res.c[:, 0], atol=1e-12)
    np.testing.assert_allclose(g[:, 0], hi + res.c[:, 1], atol=1e-12)


def test_oriented_vs_canonical():
    rng = np.random.default_rng(5)
    days = [random_day(rng, 200, trend=t) for t in (-1, 1, -1, 1)]
    o = empirical_batch(days, coords='oriented')
    c = empirical_batch(days, coords='canonical')
    L = c.long
    assert L.any() and (~L).any()
    np.testing.assert_array_equal(o.ofc[L], c.ofc[L])
    np.testing.assert_array_equal(o.ofc[~L], c.ofc[~L][:, ::-1])


def test_c_mult_i_c_zero():
    rng = np.random.default_rng(6)
    days = [random_day(rng, 300) for _ in range(4)]
    r1 = empirical_batch(days, {'param_c': 'std'}, coords='canonical')
    r2 = empirical_batch(days, {'param_c': 'std', 'c_mult': 2.0}, coords='canonical')
    r0 = empirical_batch(days, {'param_c': 'none'}, coords='canonical')
    np.testing.assert_allclose(r2.c, 2 * r1.c)
    std = np.array([d['price'].std() for d in days])
    np.testing.assert_allclose(r1.c[:, 0], std, rtol=1e-12)
    np.testing.assert_array_equal(r0.c, 0.0)
    lo = np.array([d['price'].min() for d in days])
    np.testing.assert_allclose(r0.ofc[:, 0, 0], lo)


def test_iqr_odporne_na_bad_tick():
    rng = np.random.default_rng(7)
    day = random_day(rng, 500)
    bad = {k: v.copy() for k, v in day.items()}
    bad['price'][250] *= 1.5
    c_std = empirical_batch([day, bad], {'param_c': 'std'}).c[:, 0]
    c_iqr = empirical_batch([day, bad], {'param_c': 'iqr'}).c[:, 0]
    assert c_std[1] > 3 * c_std[0]
    assert abs(c_iqr[1] - c_iqr[0]) < 0.05 * c_iqr[0]


def test_winsoryzacja_obcina_bad_tick():
    rng = np.random.default_rng(8)
    day = random_day(rng, 1000)
    day['price'][500] = day['price'].max() + 10.0
    r = empirical_batch([day], {'winsor': 0.005, 'param_c': 'iqr'}, coords='canonical')
    r_raw = empirical_batch([day], {'param_c': 'iqr'}, coords='canonical')
    assert r_raw.ofc[0, 1, 0] > day['price'].max() - 1e-9
    assert r.ofc[0, 1, 0] < np.sort(day['price'])[-2] + 1.0


def test_wagi_czasowe():
    rng = np.random.default_rng(9)
    day = random_day(rng, 300)
    # równe odstępy → wagi czasowe = wagi jednakowe
    eq = dict(day, time=np.arange(300.0), t_end=300.0)
    np.testing.assert_allclose(empirical_batch([eq], {'wtype': 'time'}).ofc,
                               empirical_batch([day], {'wtype': 'clear'}).ofc, atol=1e-12)
    # transakcje o zerowym czasie trwania (ta sama chwila co następna) nie zmieniają OFC,
    # o ile nie wyznaczają nowego min/max; parametry ważone: one_average, std
    t = np.arange(300.0)
    base = {'price': day['price'], 'time': t, 't_end': 300.0}
    idx = np.sort(rng.choice(np.arange(1, 300), 60, replace=False))
    inner = rng.uniform(day['price'].min() + 0.01, day['price'].max() - 0.01, idx.size)
    ext = {'price': np.insert(day['price'], idx, inner), 'time': np.insert(t, idx, t[idx]),
           't_end': 300.0}
    prm = {'wtype': 'time', 'param_s': 'one_average', 'param_c': 'std'}
    a = empirical_batch([base], prm)
    b = empirical_batch([ext], prm)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, atol=1e-12)
    with pytest.raises(ValueError):
        empirical_batch([day], {'wtype': 'time'})


def test_swiece_minutowe_dokladne_ekstrema():
    """OFC ze świec (zamknięcia + high/low) ma ten sam nośnik co OFC z tików przy C = 0."""
    rng = np.random.default_rng(10)
    tpm, m = 20, 120
    ticks, candles = [], []
    for _ in range(6):
        p = random_day(rng, tpm * m + 1)['price']
        body = p[1:].reshape(m, tpm)
        opens = np.concatenate([p[:1], body[:-1, -1]])
        ohlc = np.column_stack([opens, np.maximum(body.max(1), opens),
                                np.minimum(body.min(1), opens), body[:, -1]])
        ticks.append(p)
        candles.append(ohlc)
    prm = {'param_c': 'none'}
    rt = empirical_batch(ticks, prm, coords='canonical')
    rc = empirical_batch(candles, prm, source='candles', coords='canonical')
    np.testing.assert_allclose(rc.ofc[:, 0, 0], rt.ofc[:, 0, 0])
    np.testing.assert_allclose(rc.ofc[:, 1, 0], rt.ofc[:, 1, 0])
    np.testing.assert_array_equal(rc.long, rt.long)
    # słownik OHLC == tablica (M, 4)
    rd = empirical_batch([dict(zip(('open', 'high', 'low', 'close'), c.T)) for c in candles],
                         prm, source='candles', coords='canonical')
    np.testing.assert_array_equal(rd.ofc, rc.ofc)


def test_n_jobs_daje_to_samo():
    pytest.importorskip('joblib')
    rng = np.random.default_rng(11)
    days = [random_day(rng, int(rng.integers(1, 300))) for _ in range(37)]
    a = empirical_batch(days, {'wtype': 'volume'})
    b = empirical_batch(days, {'wtype': 'volume'}, n_jobs=2)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_days_from_flat():
    rng = np.random.default_rng(12)
    days = [random_day(rng, n) for n in (3, 10, 1)]
    flat = {k: np.concatenate([d[k] for d in days]) for k in ('price', 'volume')}
    ids = np.repeat([20200101, 20200102, 20200103], [3, 10, 1])
    labels, out = days_from_flat(ids, flat['price'], volume=flat['volume'])
    assert list(labels) == [20200101, 20200102, 20200103]
    for d, o in zip(days, out):
        np.testing.assert_array_equal(d['price'], o['price'])


def test_bledy_wejscia():
    with pytest.raises(ValueError):
        empirical_batch([])
    with pytest.raises(ValueError):
        empirical_batch([np.array([1.0, np.nan])])
    with pytest.raises(ValueError):
        empirical_batch([np.array([1.0, 2.0])], {'nieznany': 1})
    with pytest.raises(ValueError):
        empirical_batch([np.array([1.0, 2.0])], {'wtype': 'volume'})
    with pytest.raises(ValueError):
        empirical_batch([{'price': [1.0, 2.0], 'volume': [1.0, np.nan]}], {'wtype': 'volume'})
    # komunikat wskazuje globalny indeks dnia także przy n_jobs > 1
    days = [np.array([1.0, 2.0])] * 5 + [np.array([1.0, np.inf])]
    with pytest.raises(ValueError) as exc:
        empirical_batch(days, n_jobs=2)
    assert any('indeksie 5' in n for n in getattr(exc.value, '__notes__', []))


def test_czas_tysiac_dni():
    """Kryterium karty: 1000 dni po 500 tików w kilka sekund na jednym rdzeniu."""
    rng = np.random.default_rng(13)
    days = [random_day(rng, 500) for _ in range(1000)]
    t0 = time.perf_counter()
    empirical_batch(days, {'wtype': 'volume'})
    dt = time.perf_counter() - t0
    print(f'1000 dni x 500 tików: {dt:.2f} s')
    assert dt < 5.0
