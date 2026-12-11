"""
Tests for Grover's algorithm.

The iteration count used to be clamped to at least one. When most states are
marked the best count is zero, and one forced iteration rotates past the
marked states: marking 3 of 4 states put every shot on the unmarked one.
"""

import math

import pytest
from grover import optimal_iterations, run_local


def success_probability(k, num_qubits, num_marked):
    theta = math.asin(math.sqrt(num_marked / 2**num_qubits))
    return math.sin((2 * k + 1) * theta) ** 2


@pytest.mark.parametrize("num_qubits", range(1, 8))
def test_iteration_count_reaches_the_first_peak(num_qubits):
    """No other count before the rotation passes pi does better."""
    for num_marked in range(1, 2**num_qubits + 1):
        k = optimal_iterations(num_qubits, num_marked)
        theta = math.asin(math.sqrt(num_marked / 2**num_qubits))
        first_pass = range(int((math.pi / theta - 1) / 2) + 1)
        best = max(success_probability(j, num_qubits, num_marked) for j in first_pass)
        assert success_probability(k, num_qubits, num_marked) == pytest.approx(best), (num_marked, k)


def test_no_iterations_when_most_states_are_marked():
    assert optimal_iterations(2, 3) == 0
    assert optimal_iterations(3, 6) == 0
    assert optimal_iterations(6, 1) == 6  # the default single marked state is unchanged


@pytest.mark.parametrize(
    "marked, at_least",
    [(["00", "01", "10"], 0.65), (["1011"], 0.9), (["0101", "1100"], 0.85)],
)
def test_marked_states_dominate_the_outcomes(marked, at_least):
    shots = 2000
    counts = run_local(marked, shots=shots)
    assert sum(counts.get(state, 0) for state in marked) / shots > at_least
