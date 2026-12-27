# -*- coding: utf-8 -*-
"""Tests of the OFN core: Branch, OFNumber and the functions in pyofn.ofnumber."""
import numpy as np
import pytest

from pyofn import Branch, OFNumber
from pyofn.ofnumber import fabs, fexp, flog, fpower, scog, scog_array


@pytest.fixture
def trapezoid():
    """f(x) = 1 + x, g(x) = 5 - 2x on a non-uniform grid."""
    return OFNumber.init_trapezoid_x0x1(1, 2, 5, 3, domain_x=np.array([0.0, 0.1, 0.4, 1.0]))


@pytest.mark.parametrize('func, ref', [(fabs, np.abs), (flog, np.log), (fexp, np.exp)])
def test_elementwise_functions(trapezoid, func, ref):
    a = trapezoid - 2.5 if func is fabs else trapezoid      # fabs: both signs
    before = a.to_array(include_domain=True)
    res = func(a)
    np.testing.assert_array_equal(res.branch_f.fvalue_y, ref(a.branch_f.fvalue_y))
    np.testing.assert_array_equal(res.branch_g.fvalue_y, ref(a.branch_g.fvalue_y))
    np.testing.assert_array_equal(res.branch_f.domain_x, a.branch_f.domain_x)
    np.testing.assert_array_equal(res.branch_g.domain_x, a.branch_g.domain_x)
    np.testing.assert_array_equal(a.to_array(include_domain=True), before)


def test_flog_requires_positive_values(trapezoid):
    with pytest.raises(ValueError):
        flog(trapezoid - 1.0)                               # f(0) = 0


def test_eq_and_ne_are_complementary():
    a = OFNumber([1, 2, 3], [6, 5, 4])
    b = OFNumber([1, 2, 9], [6, 5, 4])                      # differs in one node of f
    for u, v, equal in [(a, a.copy(), True), (a, b, False),
                        (a.branch_f, a.branch_f.copy(), True), (a.branch_f, b.branch_f, False),
                        (OFNumber.init_from_scalar(3.0), 3.0, True), (a, 1.0, False),
                        (a.branch_f, 1.0, False)]:
        assert (u == v) is equal
        assert (u != v) is (not equal)


@pytest.mark.parametrize('other', [None, 'abc', (1, 2)])
def test_comparison_with_foreign_types(other):
    a = OFNumber([1, 2, 3], [6, 5, 4])
    for obj in (a, a.branch_f):
        assert (obj == other) is False
        assert (obj != other) is True
    assert a in [None, a]


def test_not_hashable_by_design():
    a = OFNumber([1, 2, 3], [6, 5, 4])
    for obj in (a, a.branch_f):
        with pytest.raises(TypeError):
            hash(obj)