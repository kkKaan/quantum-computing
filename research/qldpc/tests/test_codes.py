"""
Tests for CSS code construction and logical operators.

Each asserts a property of the code, not that the constructor returned without
raising. The failures these guard against are silent ones: a stabilizer pair
that does not commute is not a quantum code at all, and a logical operator
basis of the wrong size makes every downstream error rate meaningless.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codes import (
    CSSCode,
    gf2_rank,
    hypergraph_product_code,
    in_rowspace,
    nullspace_basis,
    repetition_code,
    surface_code,
    toric_style_hgp,
)


# ---------------------------------------------------------------------------
# the CSS condition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("distance", [3, 5, 7])
def test_surface_code_stabilizers_commute(distance):
    """H_x @ H_z.T == 0 exactly. Anything else is not a quantum code."""
    code = surface_code(distance)
    assert code.commutes()
    assert not ((code.hx @ code.hz.T) & 1).any()


@pytest.mark.parametrize("n1,n2", [(3, 3), (3, 4), (4, 5), (5, 3)])
def test_hypergraph_product_commutes_for_any_inputs(n1, n2):
    """The Tillich-Zemor product satisfies CSS by construction, not by luck."""
    code = toric_style_hgp(n1, n2)
    assert code.commutes()


def test_non_commuting_input_is_rejected():
    """A bad pair must raise at construction, not decode silently."""
    hx = np.array([[1, 1, 0]], dtype=np.uint8)
    hz = np.array([[1, 0, 0]], dtype=np.uint8)  # overlap of weight 1: anticommutes
    with pytest.raises(ValueError, match="do not commute"):
        CSSCode(hx, hz)


def test_mismatched_widths_are_rejected():
    with pytest.raises(ValueError, match="same qubits"):
        CSSCode(np.zeros((1, 4), dtype=np.uint8), np.zeros((1, 5), dtype=np.uint8))


# ---------------------------------------------------------------------------
# code parameters
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("distance", [3, 5, 7])
def test_surface_code_parameters(distance):
    """Planar surface code: n = d^2 + (d-1)^2 qubits, exactly one logical qubit."""
    code = surface_code(distance)
    assert code.n == distance**2 + (distance - 1) ** 2
    assert code.k == 1


@pytest.mark.parametrize("n1,n2", [(3, 3), (3, 4), (4, 5)])
def test_hypergraph_product_dimensions(n1, n2):
    """n = n1*n2 + m1*m2 for the product of two repetition codes."""
    h1, h2 = repetition_code(n1), repetition_code(n2)
    code = hypergraph_product_code(h1, h2)
    expected = n1 * n2 + h1.shape[0] * h2.shape[0]
    assert code.n == expected
    assert code.k >= 1


# ---------------------------------------------------------------------------
# logical operators
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("distance", [3, 5])
def test_logical_operator_count_matches_k(distance):
    code = surface_code(distance)
    assert code.logical_x().shape == (code.k, code.n)
    assert code.logical_z().shape == (code.k, code.n)


@pytest.mark.parametrize("distance", [3, 5])
def test_logicals_commute_with_the_stabilizers(distance):
    """A logical operator must be undetectable: it produces no syndrome."""
    code = surface_code(distance)
    assert not ((code.hz @ code.logical_x().T) & 1).any()
    assert not ((code.hx @ code.logical_z().T) & 1).any()


@pytest.mark.parametrize("distance", [3, 5])
def test_logicals_are_not_stabilizers(distance):
    """If a 'logical' were in the stabilizer group it would act trivially."""
    code = surface_code(distance)
    for op in code.logical_x():
        assert not in_rowspace(op, code.hx), "X logical is actually an X stabilizer"
    for op in code.logical_z():
        assert not in_rowspace(op, code.hz), "Z logical is actually a Z stabilizer"


def test_logical_x_and_z_anticommute():
    """The paired logicals must anticommute, or they address no qubit."""
    code = surface_code(3)
    overlap = (code.logical_x() @ code.logical_z().T) & 1
    assert overlap.shape == (1, 1)
    assert overlap[0, 0] == 1


# ---------------------------------------------------------------------------
# the success criterion itself
# ---------------------------------------------------------------------------
def test_stabilizer_residual_is_not_a_logical_error():
    """Correcting to a different member of the same coset is a success.

    This is the degeneracy that makes ``error == correction`` the wrong way to
    grade a quantum decoder.
    """
    code = surface_code(3)
    # X-type residuals are stabilizers when they lie in the row space of H_x.
    # H_z rows are Z-stabilizers; read as an X pattern they generally are not
    # stabilizers at all, which is why they belong in the failing test below.
    for stabilizer in code.hx:
        assert not code.is_logical_x_error(stabilizer)
    for combo in ((0, 1), (0, 2), (1, 2)):
        product = np.bitwise_xor.reduce(code.hx[list(combo)], axis=0)
        assert not code.is_logical_x_error(product), "a product of stabilizers is still one"
    assert not code.is_logical_x_error(np.zeros(code.n, dtype=np.uint8))


def test_logical_residual_is_a_logical_error():
    code = surface_code(3)
    for op in code.logical_x():
        assert code.is_logical_x_error(op)


def test_cached_logicals_cannot_be_corrupted():
    """k and the logical operators are computed once, so their inputs are frozen.

    Grading asks for the logical operators on every sample; recomputing them
    each time dominated the benchmark's timings. Caching is only sound if the
    checks cannot change afterwards and callers cannot edit the cached basis.
    """
    base = surface_code(3)
    hz = base.hz.copy()
    code = CSSCode(base.hx, hz)
    with pytest.raises(ValueError, match="read-only"):
        code.hz[0, 0] ^= 1
    hz[0, 0] ^= 1  # the caller's own array is copied, not frozen
    assert code.k == 1

    handed_out = code.logical_x()
    handed_out[:] = 0
    assert code.logical_x().any()
    assert code.is_logical_x_error(code.logical_x()[0])


def test_residual_outside_the_codespace_is_an_error():
    """A residual with a non-zero syndrome has not been corrected at all."""
    code = surface_code(3)
    single = np.zeros(code.n, dtype=np.uint8)
    single[0] = 1
    assert ((code.hz @ single) & 1).any(), "this test needs a detectable error"
    assert code.is_logical_x_error(single)


# ---------------------------------------------------------------------------
# the GF(2) helpers
# ---------------------------------------------------------------------------
def test_gf2_rank_is_not_real_rank():
    rows = np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=np.uint8)
    assert gf2_rank(rows) == 2
    assert np.linalg.matrix_rank(rows.astype(float)) == 3


def test_nullspace_basis_is_annihilated():
    rows = np.array([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=np.uint8)
    basis = nullspace_basis(rows)
    assert basis.shape[0] == rows.shape[1] - gf2_rank(rows)
    assert not ((rows @ basis.T) & 1).any()
