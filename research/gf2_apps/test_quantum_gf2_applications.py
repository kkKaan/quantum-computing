"""
Tests for the QEC decoder, the Clifford simulator and the graph state check.

All three called get_secret_integer_bitwise, which returns a null-space
vector, where they needed a linear solve or a rank, and reported success
regardless. The QEC decoder returned n + 1 bits that ignored the syndrome,
every determined Pauli measurement came out +1, and a graph was not
isomorphic to itself. The simulator's S and CNOT updates also got stabilizer
signs wrong, so measurements are checked against a state-vector computation.
"""

import itertools
import random
from functools import reduce

import numpy as np
import pytest
from gf2_solver import gf2_rank_bitwise
from quantum_gf2_applications import CliffordSimulator, GraphStateProcessor, QuantumErrorCorrection


# ---------------------------------------------------------------------------
# QEC decoding
# ---------------------------------------------------------------------------
def syndrome_of(checks, pattern):
    return [sum(h & int(b) for h, b in zip(row, pattern)) & 1 for row in checks]


@pytest.mark.parametrize("code_type", ["steane", "shor"])
def test_every_syndrome_gets_a_correction_that_reproduces_it(code_type):
    qec = QuantumErrorCorrection(code_type)
    n = len(qec.H_z[0])
    for syndrome_z in itertools.product((0, 1), repeat=len(qec.H_z)):
        for syndrome_x in itertools.product((0, 1), repeat=len(qec.H_x)):
            x_corr, z_corr, _ = qec.syndrome_decode_bitwise(list(syndrome_x), list(syndrome_z))
            assert len(x_corr) == len(z_corr) == n
            assert syndrome_of(qec.H_z, x_corr) == list(syndrome_z)
            assert syndrome_of(qec.H_x, z_corr) == list(syndrome_x)


def test_a_syndrome_no_error_produces_gets_no_correction():
    qec = QuantumErrorCorrection("steane")
    qec.H_z = [[1, 1, 0], [1, 1, 0]]  # the same check twice: [1, 0] cannot occur
    x_corr, _, _ = qec.syndrome_decode_bitwise([], [1, 0])
    assert x_corr is None


def test_only_corrections_that_reproduce_the_syndrome_count(monkeypatch, capsys):
    """The cycle simulation used to count every cycle as a successful correction."""
    qec = QuantumErrorCorrection("steane")
    qec.H_x = qec.H_z = [[0, 0, 0]]  # a check no error can trip
    monkeypatch.setattr(random, "randint", lambda a, b: 1)  # so every syndrome bit is 1
    qec.simulate_error_correction_cycle(error_rate=1.0, num_cycles=5)
    assert "Successful corrections: 0/5" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Clifford simulation, checked against a state vector
# ---------------------------------------------------------------------------
X = np.array([[0, 1], [1, 0]])
PAULI = {(0, 0): np.eye(2), (1, 0): X, (0, 1): np.diag([1, -1]), (1, 1): np.array([[0, -1j], [1j, 0]])}
GATES = {"H": np.array([[1, 1], [1, -1]]) / np.sqrt(2), "S": np.diag([1, 1j])}


def on_qubit(gate, qubit, n):
    return reduce(np.kron, [gate if q == qubit else np.eye(2) for q in range(n)])


def cnot(control, target, n):
    return on_qubit(np.diag([1, 0]), control, n) + on_qubit(np.diag([0, 1]), control, n) @ on_qubit(
        X, target, n
    )


def test_hssh_prepares_one():
    """H S S H |0> = |1>, so the stabilizer must end as -Z and Z must read 1."""
    sim = CliffordSimulator(1)
    for apply in (sim.apply_hadamard_bitwise, sim.apply_phase_bitwise, sim.apply_phase_bitwise):
        apply(0)
    sim.apply_hadamard_bitwise(0)
    assert sim.stabilizer_matrix[0] == [0, 1, 1]
    assert sim.measure_pauli_bitwise([0, 1])[0] == 1


def test_determined_measurements_match_a_state_vector():
    n = 3
    rng = random.Random(11)
    for _ in range(60):
        sim = CliffordSimulator(n)
        state = np.zeros(2**n, dtype=complex)
        state[0] = 1
        for _ in range(12):
            gate = rng.choice(["H", "S", "CNOT"])
            if gate == "CNOT":
                control, target = rng.sample(range(n), 2)
                sim.apply_cnot_bitwise(control, target)
                state = cnot(control, target, n) @ state
            else:
                qubit = rng.randrange(n)
                (sim.apply_hadamard_bitwise if gate == "H" else sim.apply_phase_bitwise)(qubit)
                state = on_qubit(GATES[gate], qubit, n) @ state

        determined = 0
        for bits in itertools.product((0, 1), repeat=2 * n):
            operator = reduce(np.kron, [PAULI[(x, z)] for x, z in zip(bits[:n], bits[n:])])
            expectation = np.vdot(state, operator @ state).real
            if abs(abs(expectation) - 1) < 1e-9:
                determined += 1
                outcome, _ = sim.measure_pauli_bitwise(list(bits))
                assert outcome == (0 if expectation > 0 else 1), (bits, expectation)
        assert determined == 2**n  # the stabilizer group of a pure state


# ---------------------------------------------------------------------------
# graph isomorphism
# ---------------------------------------------------------------------------
def graph(n, edges):
    g = GraphStateProcessor(n)
    for u, v in edges:
        g.add_edge_bitwise(u, v)
    return g


def brute_force_isomorphic(a, b):
    n = len(a.adjacency_matrix)
    return any(
        all(a.adjacency_matrix[i][j] == b.adjacency_matrix[p[i]][p[j]] for i in range(n) for j in range(n))
        for p in itertools.permutations(range(n))
    )


def test_a_graph_is_isomorphic_to_itself_and_its_relabellings():
    path = graph(4, [(0, 1), (1, 2), (2, 3)])
    relabelled = graph(4, [(2, 0), (0, 3), (3, 1)])
    assert path.graph_isomorphism_check_bitwise(path)[0]
    assert path.graph_isomorphism_check_bitwise(relabelled)[0]


def test_equal_invariants_do_not_make_graphs_isomorphic():
    """A hexagon and two triangles: same degrees, same GF(2) rank, not isomorphic."""
    hexagon = graph(6, [(i, (i + 1) % 6) for i in range(6)])
    triangles = graph(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    assert gf2_rank_bitwise(hexagon.adjacency_matrix) == gf2_rank_bitwise(triangles.adjacency_matrix)
    assert not hexagon.graph_isomorphism_check_bitwise(triangles)[0]


def test_isomorphism_check_agrees_with_brute_force():
    rng = random.Random(9)
    n = 5
    pairs = list(itertools.combinations(range(n), 2))
    verdicts = []
    for _ in range(150):
        edges = [e for e in pairs if rng.random() < 0.5]
        a = graph(n, edges)
        if rng.random() < 0.5:
            perm = rng.sample(range(n), n)
            b = graph(n, [(perm[u], perm[v]) for u, v in edges])  # isomorphic by construction
        else:
            b = graph(n, [e for e in pairs if rng.random() < 0.5])
        expected = brute_force_isomorphic(a, b)
        assert a.graph_isomorphism_check_bitwise(b)[0] == expected
        verdicts.append(expected)
    assert any(verdicts) and not all(verdicts)
