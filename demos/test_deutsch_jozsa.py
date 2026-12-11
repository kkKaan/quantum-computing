"""
Tests for the Deutsch and Deutsch-Jozsa circuits.

Each circuit is simulated and its outcomes are compared with the outcomes that
the function named in its comment allows. create_circuit_4d used to control the
ancilla from q[1] instead of q[3], so it implemented x0 ^ x1 ^ (x1 & x2) rather
than the documented x0 ^ x3 ^ (x1 & x2) (GitHub issue #1). Both functions are
balanced, so a balanced/constant verdict cannot tell them apart; the set of
outcomes can.
"""

import itertools

import pytest
from deutsch_jozsa import (
    create_circuit_1,
    create_circuit_3xor,
    create_circuit_4d,
    create_circuit_x,
    create_circuit_x1,
)
from qiskit import transpile
from qiskit_aer import AerSimulator


def allowed_outcomes(f, n):
    """Measurement outcomes Deutsch-Jozsa can produce for the oracle ``f``.

    After the final Hadamards the amplitude of ``|y>`` is
    ``2**-n * sum_x (-1)**(f(x) + x.y)``, so ``y`` can be observed exactly when
    that sum is non-zero. Outcomes are returned as Qiskit count keys, which put
    the highest classical bit first.
    """
    outcomes = set()
    for y in itertools.product((0, 1), repeat=n):
        amplitude = sum(
            (-1) ** (f(x) ^ (sum(a & b for a, b in zip(x, y)) & 1))
            for x in itertools.product((0, 1), repeat=n)
        )
        if amplitude:
            outcomes.add("".join(str(bit) for bit in reversed(y)))
    return outcomes


def measure(circuit, shots=2048):
    simulator = AerSimulator(seed_simulator=1)
    return simulator.run(transpile(circuit, simulator), shots=shots).result().get_counts()


CIRCUITS = {
    "x": (create_circuit_x, lambda x: x[0], 1),
    "1": (create_circuit_1, lambda x: 1, 1),
    "3xor": (create_circuit_3xor, lambda x: x[0] ^ x[1] ^ x[2], 3),
    "x1": (create_circuit_x1, lambda x: 1, 2),
    "4d": (create_circuit_4d, lambda x: x[0] ^ x[3] ^ (x[1] & x[2]), 4),
}


@pytest.mark.parametrize("name", CIRCUITS)
def test_outcomes_match_the_documented_function(name):
    build, f, n = CIRCUITS[name]
    assert set(measure(build())) == allowed_outcomes(f, n)


def test_4d_oracle_reads_x3():
    """x3 enters f linearly, so c[3] must read 1 on every shot (it read 0 before the fix)."""
    counts = measure(create_circuit_4d())
    assert all(key[0] == "1" for key in counts), counts  # key[0] is c[3]
