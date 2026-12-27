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


@pytest.mark.parametrize('values', [[], [[1, 2], [3, 4]], [1, np.nan, 3], [1, np.inf, 3]])
def test_branch_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        Branch(values)


@pytest.mark.parametrize('domain', [
    [0, 1],                 # wrong length
    [0, 0.7, 0.5],          # not increasing
    [0, 0.5, 0.5],          # repeated node
    [-0.1, 0.5, 1],         # below 0
    [0, 0.5, 1.1],          # above 1
    [0, np.nan, 1],
])
def test_branch_rejects_invalid_domain(domain):
    with pytest.raises(ValueError):
        Branch([1, 2, 3], domain_x=domain)


def test_branch_does_not_share_memory_with_input():
    y, x = np.array([1.0, 2.0, 3.0]), np.array([0.0, 0.5, 1.0])
    b = Branch(y, domain_x=x)
    y[0], x[1] = 100.0, 0.9
    np.testing.assert_array_equal(b.fvalue_y, [1, 2, 3])
    np.testing.assert_array_equal(b.domain_x, [0, 0.5, 1])


def test_domain_given_as_list():
    x = [0, 0.2, 1]
    np.testing.assert_allclose(Branch.init_linear_ab(2, 1, domain_x=x).fvalue_y, [1, 1.4, 3])
    np.testing.assert_allclose(Branch.init_linear_x0x1(1, 3, domain_x=x).fvalue_y, [1, 1.4, 3])
    b = Branch([1, 3]).change_domain(x)
    np.testing.assert_allclose(b.fvalue_y, [1, 1.4, 3])
    assert b.dim == 3


def test_branches_are_not_aliased():
    b = Branch([1, 2, 3])
    a = OFNumber(b, b)
    a.branch_f.fvalue_y[0] = 100.0
    assert a.branch_g.fvalue_y[0] == 1.0
    assert b.fvalue_y[0] == 1.0


def test_branches_must_share_domain():
    f = Branch([1, 2, 3], domain_x=[0, 0.5, 1])
    with pytest.raises(ValueError):
        OFNumber(f, Branch([5, 4, 3], domain_x=[0, 0.4, 1]))
    with pytest.raises(ValueError):
        OFNumber(f, Branch([5, 3]))
    g = Branch([5, 4, 3], domain_x=[0, 0.4, 1]).change_domain(f.domain_x)
    assert np.isfinite(OFNumber(f, g).defuzzy())            # explicit resampling is fine


def test_ofnumber_rejects_wrong_branch_type():
    with pytest.raises(ValueError):
        OFNumber([1, 2, 3], 'abc')

