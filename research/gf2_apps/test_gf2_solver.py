"""
Tests for the GF(2) solver helpers.

get_secret_integer_bitwise returns a vector of the null space, a solution of
A x = 0. Several callers used it to solve A x = b or to compute a rank, and
reported success for wrong answers. solve_gf2_bitwise and gf2_rank_bitwise
are what those callers needed, so they are checked against brute force.
"""

import itertools
import random

import numpy as np
from gf2_solver import get_secret_integer_bitwise, gf2_rank_bitwise, pack_vector, solve_gf2_bitwise


def mat_vec(matrix, x):
    return [sum(a & b for a, b in zip(row, x)) & 1 for row in matrix]


def random_matrix(rng, m, n):
    return [[rng.getrandbits(1) for _ in range(n)] for _ in range(m)]


def test_solution_satisfies_the_system():
    rng = random.Random(5)
    for _ in range(300):
        matrix = random_matrix(rng, rng.randint(1, 8), rng.randint(1, 8))
        b = mat_vec(matrix, [rng.getrandbits(1) for _ in range(len(matrix[0]))])
        x = solve_gf2_bitwise(matrix, b)
        assert x is not None
        assert mat_vec(matrix, x) == b


def test_none_exactly_when_no_solution_exists():
    assert solve_gf2_bitwise([[1, 1], [1, 1]], [1, 0]) is None  # x0 + x1 cannot be 1 and 0
    rng = random.Random(6)
    for _ in range(300):
        matrix = random_matrix(rng, rng.randint(1, 5), rng.randint(1, 4))
        b = [rng.getrandbits(1) for _ in matrix]
        solvable = any(mat_vec(matrix, x) == b for x in itertools.product((0, 1), repeat=len(matrix[0])))
        assert (solve_gf2_bitwise(matrix, b) is not None) == solvable


def test_a_null_space_vector_is_not_a_solution():
    """The substitution the callers made: it satisfies A x = 0, whatever b is."""
    matrix, b = [[1, 1, 0], [0, 1, 1]], [1, 0]
    null_vector = [int(bit) for bit in get_secret_integer_bitwise(matrix)[0]]
    assert mat_vec(matrix, null_vector) == [0, 0]
    assert mat_vec(matrix, solve_gf2_bitwise(matrix, b)) == b


def test_rank_matches_the_size_of_the_row_space():
    rng = random.Random(7)
    for _ in range(200):
        rows = random_matrix(rng, rng.randint(1, 5), rng.randint(1, 5))
        columns = list(zip(*rows))
        span = {tuple(mat_vec(columns, coeffs)) for coeffs in itertools.product((0, 1), repeat=len(rows))}
        assert 2 ** gf2_rank_bitwise(rows) == len(span)


def test_rank_is_over_gf2_not_the_reals():
    rows = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    assert gf2_rank_bitwise(rows) == 2
    assert np.linalg.matrix_rank(np.array(rows, dtype=float)) == 3
    assert gf2_rank_bitwise([]) == 0


def test_pack_vector_keeps_every_bit_of_numpy_input():
    """A NumPy integer shifts within its own width; past it the bit used to vanish."""
    bits = np.zeros(70, dtype=np.uint8)
    bits[9] = bits[66] = 1
    assert pack_vector(bits) == (1 << 9) | (1 << 66)
