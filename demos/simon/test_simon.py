"""
Tests for Simon's algorithm and its GF(2) postprocessing.

These exist because the implementation previously failed silently: the circuit
was correct, the classical postprocessing was not, and nothing in the repository
asserted that the secret actually came back. Every test here checks an outcome,
not that the code merely ran.
"""

import random

import numpy as np
import pytest
from simon import (
    adotz,
    collect_equations,
    gf2_rank,
    is_fully_independent,
    recover_secret,
    simon_circuit,
    simon_oracle,
)


# ---------------------------------------------------------------------------
# resource usage
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("secret", ["101", "11010", "10110101"])
def test_circuit_uses_two_qubits_per_bit(secret):
    """Simon's problem needs 2n qubits, not 4n.

    A statevector holds 2**qubits amplitudes, so an extra factor of n in the
    qubit count squares the simulation cost: 2**32 rather than 2**16 at n=8.
    The oracle used to allocate 4n and leave half of them idle.
    """
    n = len(secret)
    assert simon_circuit(secret).num_qubits == 2 * n
    assert simon_oracle(secret).num_qubits == 2 * n


def test_oracle_touches_every_qubit_it_allocates():
    oracle = simon_oracle("11010")
    used = {oracle.find_bit(q).index for inst in oracle.data for q in inst.qubits}
    assert used == set(range(oracle.num_qubits)), "allocated qubits left idle"


# ---------------------------------------------------------------------------
# the circuit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("secret", ["101", "1011", "11010", "0110"])
def test_every_measurement_is_orthogonal_to_the_secret(secret):
    """The defining property of Simon's circuit: every outcome y has y . s = 0."""
    equations = collect_equations(secret, shots=2048)
    assert equations, "circuit produced no non-zero outcomes"
    for y in equations:
        assert adotz(y, secret) == 0, f"{y} is not orthogonal to {secret}"


# ---------------------------------------------------------------------------
# postprocessing - the part that was wrong
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("secret", ["101", "1011", "11010", "0110", "1110"])
def test_secret_is_recovered_exactly(secret):
    equations = collect_equations(secret, shots=4096)
    assert recover_secret(equations, len(secret)) == secret


def test_odd_weight_secret_is_recovered():
    """The specific case the previous implementation could never solve.

    It searched for the secret among the measurements. Measurements satisfy
    y . s = 0, while s . s = 1 for an odd-weight s, so s is not a possible
    outcome and the search found nothing at all.
    """
    secret = "11010"  # weight 3
    assert adotz(secret, secret) == 1, "this test needs an odd-weight secret"
    equations = collect_equations(secret, shots=4096)
    assert secret not in equations, "an odd-weight secret cannot be measured"
    assert recover_secret(equations, len(secret)) == secret


def test_recovery_from_hand_written_equations():
    """Deterministic check, independent of the simulator."""
    equations = ["01110", "01011", "00100", "10111"]
    assert recover_secret(equations, 5) == "11010"


def test_insufficient_equations_return_none():
    """Fewer than n-1 independent equations leaves the secret undetermined."""
    assert recover_secret(["01110", "01011"], 5) is None
    assert recover_secret([], 5) is None


# ---------------------------------------------------------------------------
# GF(2) rank, which is not real rank
# ---------------------------------------------------------------------------
def test_gf2_rank_differs_from_real_rank():
    """The rows XOR to zero: dependent over GF(2), independent over the reals."""
    rows = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
    assert gf2_rank(rows) == 2
    assert np.linalg.matrix_rank(np.array(rows, dtype=float)) == 3
    assert not is_fully_independent(np.array(rows))


def test_gf2_rank_basic_cases():
    assert gf2_rank([[1, 0], [0, 1]]) == 2
    assert gf2_rank([[1, 1], [1, 1]]) == 1
    assert gf2_rank([[0, 0], [0, 0]]) == 0
    assert is_fully_independent(np.eye(4, dtype=int))


def test_gf2_rank_matches_brute_force_on_random_matrices():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 5)
        rows = [[rng.getrandbits(1) for _ in range(n)] for _ in range(n)]
        # brute force: size of the span
        span = {0}
        for r in rows:
            v = int("".join(str(b) for b in reversed(r)), 2)
            span |= {x ^ v for x in span}
        assert 2 ** gf2_rank(rows) == len(span)
