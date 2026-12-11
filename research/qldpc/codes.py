"""
CSS code constructions and their logical operators.

Everything here is GF(2) linear algebra, so it delegates to the `gf2` package
rather than reimplementing rank and null space. A CSS code is a pair of parity
check matrices H_x, H_z over the same n qubits satisfying H_x H_z^T = 0; that
condition is what makes the X and Z stabilizers commute, and it is checked on
construction rather than assumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import gf2
import numpy as np


def _rows_to_matrix(rows: np.ndarray) -> gf2.SparseGF2Matrix:
    """Wrap a dense 0/1 array as a gf2 matrix."""
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.size == 0:
        return gf2.SparseGF2Matrix(rows.shape[0], rows.shape[1] if rows.ndim > 1 else 0)
    return gf2.SparseGF2Matrix(rows.shape[0], rows.shape[1], rows.tolist())


def _to_array(matrix: gf2.SparseGF2Matrix) -> np.ndarray:
    return np.array(matrix.to_dense(), dtype=np.uint8)


def gf2_rank(rows: np.ndarray) -> int:
    """Rank over GF(2) of a dense 0/1 array."""
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.size == 0:
        return 0
    return gf2.rank(_rows_to_matrix(rows))


def nullspace_basis(rows: np.ndarray, n_cols: int | None = None) -> np.ndarray:
    """Basis of the GF(2) null space of ``rows``, as a (dim, n_cols) array."""
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.size == 0 or rows.shape[0] == 0:
        n = n_cols if n_cols is not None else 0
        return np.eye(n, dtype=np.uint8)
    basis = gf2.nullspace(_rows_to_matrix(rows))
    if not basis:
        return np.zeros((0, rows.shape[1]), dtype=np.uint8)
    return np.array(basis, dtype=np.uint8)


def row_reduce(rows: np.ndarray) -> np.ndarray:
    """Row-reduced form with zero rows dropped."""
    rows = np.asarray(rows, dtype=np.uint8)
    if rows.size == 0 or rows.shape[0] == 0:
        return rows.reshape(0, rows.shape[1] if rows.ndim > 1 else 0)
    reduced = gf2.reduced_row_echelon_form(_rows_to_matrix(rows))
    return _to_array(reduced.matrix)


def _read_only(rows: np.ndarray) -> np.ndarray:
    """A read-only uint8 copy of ``rows``."""
    rows = np.array(rows, dtype=np.uint8)
    rows.flags.writeable = False
    return rows


def in_rowspace(vector: np.ndarray, rows: np.ndarray) -> bool:
    """Is ``vector`` in the GF(2) row space of ``rows``?"""
    rows = np.asarray(rows, dtype=np.uint8)
    vector = np.asarray(vector, dtype=np.uint8)
    if rows.shape[0] == 0:
        return not vector.any()
    stacked = np.vstack([rows, vector])
    return gf2_rank(stacked) == gf2_rank(rows)


@dataclass
class CSSCode:
    """A CSS code given by its two parity check matrices.

    Attributes:
        hx: (mx, n) X-type checks. Detects Z errors.
        hz: (mz, n) Z-type checks. Detects X errors.
        name: Human-readable label used in benchmark output.

    ``k`` and the logical operators are computed once and cached, because
    grading a decode needs them on every sample. ``hx`` and ``hz`` are stored
    as read-only copies so that the cache cannot go stale.
    """

    hx: np.ndarray
    hz: np.ndarray
    name: str = "CSS"

    def __post_init__(self):
        self.hx = _read_only(self.hx)
        self.hz = _read_only(self.hz)
        if self.hx.shape[1] != self.hz.shape[1]:
            raise ValueError(
                f"H_x and H_z must act on the same qubits: {self.hx.shape[1]} vs {self.hz.shape[1]}"
            )
        if not self.commutes():
            raise ValueError("H_x @ H_z.T != 0; these stabilizers do not commute")

    @property
    def n(self) -> int:
        """Number of physical qubits."""
        return self.hx.shape[1]

    @cached_property
    def k(self) -> int:
        """Number of logical qubits."""
        return self.n - gf2_rank(self.hx) - gf2_rank(self.hz)

    def commutes(self) -> bool:
        """The CSS condition H_x H_z^T = 0 over GF(2)."""
        if self.hx.shape[0] == 0 or self.hz.shape[0] == 0:
            return True
        return not ((self.hx @ self.hz.T) & 1).any()

    def logical_x(self) -> np.ndarray:
        """A basis of X logical operators, as a (k, n) array.

        X logicals commute with every Z check, so they live in ker(H_z); those
        that are themselves X stabilizers (the row space of H_x) act trivially
        and are quotiented out.
        """
        return self._logical_x_basis.copy()

    def logical_z(self) -> np.ndarray:
        """A basis of Z logical operators, as a (k, n) array."""
        return self._logical_z_basis.copy()

    @cached_property
    def _logical_x_basis(self) -> np.ndarray:
        return self._logicals(self.hz, self.hx)

    @cached_property
    def _logical_z_basis(self) -> np.ndarray:
        return self._logicals(self.hx, self.hz)

    def _logicals(self, commute_with: np.ndarray, quotient_by: np.ndarray) -> np.ndarray:
        kernel = nullspace_basis(commute_with, self.n)
        stabilizers = row_reduce(quotient_by)

        chosen: list[np.ndarray] = []
        current = stabilizers
        for candidate in kernel:
            if not in_rowspace(candidate, current):
                chosen.append(candidate)
                current = np.vstack([current, candidate]) if current.shape[0] else candidate[None, :]
            if len(chosen) == self.k:
                break
        if not chosen:
            return np.zeros((0, self.n), dtype=np.uint8)
        return np.array(chosen, dtype=np.uint8)

    def syndrome_x(self, z_error: np.ndarray) -> np.ndarray:
        """X-check syndrome produced by a Z error."""
        return (self.hx @ np.asarray(z_error, dtype=np.uint8)) & 1

    def syndrome_z(self, x_error: np.ndarray) -> np.ndarray:
        """Z-check syndrome produced by an X error."""
        return (self.hz @ np.asarray(x_error, dtype=np.uint8)) & 1

    def is_logical_x_error(self, residual: np.ndarray) -> bool:
        """Does an X-type residual act as a logical operator?

        Decoding succeeds when error XOR correction is a *stabilizer*, not when
        it is zero. Degenerate codes have many distinct errors with the same
        syndrome, and correcting to a different member of the same coset is a
        perfectly good outcome. The failure condition is that the residual
        anticommutes with some Z logical.

        Grading a decoder on ``error == correction`` instead of this
        systematically understates it, because every degenerate success is
        counted as a failure.
        """
        residual = np.asarray(residual, dtype=np.uint8)
        if ((self.hz @ residual) & 1).any():
            return True  # not even back in the codespace
        logicals = self._logical_z_basis
        if logicals.shape[0] == 0:
            return False
        return bool(((logicals @ residual) & 1).any())

    def is_logical_z_error(self, residual: np.ndarray) -> bool:
        """Does a Z-type residual act as a logical operator?"""
        residual = np.asarray(residual, dtype=np.uint8)
        if ((self.hx @ residual) & 1).any():
            return True
        logicals = self._logical_x_basis
        if logicals.shape[0] == 0:
            return False
        return bool(((logicals @ residual) & 1).any())

    def __repr__(self):
        return f"CSSCode({self.name}, n={self.n}, k={self.k}, mx={self.hx.shape[0]}, mz={self.hz.shape[0]})"


# ---------------------------------------------------------------------------
# constructions
# ---------------------------------------------------------------------------
def repetition_code(n: int) -> np.ndarray:
    """(n-1, n) parity check matrix of the length-n repetition code."""
    return _to_array(gf2.repetition_matrix(n))


def hypergraph_product_code(h1: np.ndarray, h2: np.ndarray, name: str = "HGP") -> CSSCode:
    """Tillich-Zemor hypergraph product of two classical codes.

    Satisfies the CSS condition for any inputs, which is what makes it the
    workhorse construction for quantum LDPC codes.
    """
    m1 = _rows_to_matrix(np.asarray(h1, dtype=np.uint8))
    m2 = _rows_to_matrix(np.asarray(h2, dtype=np.uint8))
    hx, hz = gf2.hypergraph_product(m1, m2)
    return CSSCode(_to_array(hx), _to_array(hz), name=name)


def surface_code(distance: int) -> CSSCode:
    """Planar surface code of the given odd distance.

    This is the hypergraph product of two repetition codes: n = d^2 + (d-1)^2
    qubits and exactly one logical qubit.
    """
    hx, hz = gf2.surface_code_matrix(distance)
    return CSSCode(_to_array(hx), _to_array(hz), name=f"surface d={distance}")


def toric_style_hgp(n1: int, n2: int) -> CSSCode:
    """Hypergraph product of two repetition codes of possibly different length."""
    return hypergraph_product_code(
        repetition_code(n1), repetition_code(n2), name=f"HGP({n1},{n2})"
    )
