"""
Simon's algorithm: quantum circuit plus the GF(2) postprocessing that turns
measurement outcomes into the hidden string.

Run this file directly to sample the circuit for several secrets and check that
each one is recovered exactly.
"""

import itertools

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def simon_oracle(b):
    """
    Returns a Simon oracle for bitstring b

    :param b: The bitstring for the Simon oracle
    :return: The Simon oracle as a QuantumCircuit
    """
    b = b[::-1]  # reverse b for easy iteration
    n = len(b)
    # Simon's problem needs 2n qubits: n for the input register, n for the
    # output. Allocating 4n left half of them idle and squared the simulation
    # cost, since a statevector is 2**qubits amplitudes -- 2**32 instead of
    # 2**16 at n=8, which is the difference between instant and impossible.
    qc = QuantumCircuit(n * 2)
    # Do copy; |x>|0> -> |x>|x>
    for q in range(n):
        qc.cx(q, q + n)
    if '1' not in b:
        return qc  # 1:1 mapping, so just exit
    i = b.find('1')  # index of first non-zero bit in b
    # Do |x> -> |s.x> on condition that q_i is 1
    for q in range(n):
        if b[q] == '1':
            qc.cx(i, (q) + n)
    return qc


def simon_circuit(s):
    """
    Creates and executes Simon's circuit for a given secret string s.

    :param s: The secret string for the Simon oracle
    :return: The final simon circuit with the secret string s
    """
    n = len(s)
    simon_circuit = QuantumCircuit(n * 2, n)

    simon_circuit.h(range(n))

    simon_circuit.barrier()
    simon_circuit &= simon_oracle(s)  # Adding the oracle to the circuit
    simon_circuit.barrier()

    simon_circuit.h(range(n))
    simon_circuit.measure(range(n), range(n))
    # print(simon_circuit)
    return simon_circuit


def run_simon_circuit(simon_circuit, shots):
    """
    Executes the Simon circuit on a quantum simulator.

    :param simon_circuit: The Simon circuit to run
    :param shots: The number of times to run the simulation
    :return: The result of the simulation as a histogram of bitstrings
    """
    simulator = AerSimulator()  # QasmSimulator is pending deprecation
    compiled_circuit = transpile(simon_circuit, simulator)
    job = simulator.run(compiled_circuit, shots=shots)
    result = job.result()
    counts = result.get_counts()
    counts = [key for key in counts if key != '0' * len(key)]
    return counts


def gf2_rank(rows):
    """
    Rank of a binary matrix over GF(2).

    :param rows: Sequence of equal-length 0/1 sequences.
    :return: The GF(2) rank.

    Rank over the reals is a different quantity and disagrees with this on
    about 9% of random binary matrices -- [[1,1,0],[0,1,1],[1,0,1]] has real
    rank 3 but GF(2) rank 2, because the three rows XOR to zero. Simon's
    algorithm lives entirely in GF(2), so the distinction matters.
    """
    packed = [int("".join(str(int(b)) for b in reversed(list(row))), 2) for row in rows]
    n_cols = len(list(rows[0])) if len(rows) else 0
    rank, bit = 0, 1
    for _ in range(n_cols):
        pivot = next((i for i in range(rank, len(packed)) if packed[i] & bit), None)
        if pivot is not None:
            packed[rank], packed[pivot] = packed[pivot], packed[rank]
            for i in range(rank + 1, len(packed)):
                if packed[i] & bit:
                    packed[i] ^= packed[rank]
            rank += 1
        bit <<= 1
    return rank


def is_fully_independent(matrix):
    """
    Check whether a square binary matrix has full rank over GF(2).

    :param matrix: A numpy array representing the matrix.
    :return: True if the matrix is of full GF(2) rank, False otherwise.
    """
    if matrix.shape[0] != matrix.shape[1]:
        return False
    return gf2_rank(matrix.tolist()) == matrix.shape[0]


def find_all_independent_subsets(equations, n):
    """
    Finds all subsets of size n that are linearly independent.

    :param equations: List of equations, where each is represented as a bit string.
    :param n: Size of each subset, and the number of bits in each equation.
    :return: A list of all independent subsets, each subset is a list of bit strings.
    """
    all_subsets = list(itertools.combinations(equations, n))
    print("Number of subsets:")
    print(len(all_subsets))
    print(all_subsets[:3])
    independent_subsets = []
    for subset in all_subsets:
        # Convert subset to matrix
        matrix = np.array([[int(bit) for bit in eq] for eq in subset])
        if is_fully_independent(matrix):
            independent_subsets.append(subset)
    return independent_subsets


def adotz(a, z):
    """
    Computes the dot product of two binary strings a and z.

    :param a: The first binary string
    :param z: The second binary string
    :return: The dot product of a and z
    """
    return sum([int(a[i]) * int(z[i]) for i in range(len(a))]) % 2


def recover_secret(equations, n):
    """
    Recover Simon's hidden string from the measured equations.

    Each measurement y satisfies y . s = 0 over GF(2), so s is the non-trivial
    vector in the null space of the matrix of measurements. Once n-1
    independent equations have been collected that null space is
    one-dimensional and s is determined.

    :param equations: Measured bit strings, each of length n.
    :param n: Length of the secret string.
    :return: The secret as a bit string, or None if the equations do not yet
        pin it down (fewer than n-1 independent measurements).

    This replaces an earlier search that looked for the secret *among* the
    measurements. That can never work for an odd-weight secret: measurements
    satisfy y . s = 0, while s . s = 1 when s has odd weight, so s is not a
    possible measurement outcome. For s = 11010 the old code silently found
    nothing at all.
    """
    rows = [[int(bit) for bit in eq] for eq in equations]
    if not rows:
        return None

    # Reduced row echelon form over GF(2).
    packed = [int("".join(str(b) for b in reversed(r)), 2) for r in rows]
    pivots, rank, bit = [], 0, 1
    for col in range(n):
        pivot = next((i for i in range(rank, len(packed)) if packed[i] & bit), None)
        if pivot is not None:
            packed[rank], packed[pivot] = packed[pivot], packed[rank]
            for i in range(len(packed)):
                if i != rank and packed[i] & bit:
                    packed[i] ^= packed[rank]
            pivots.append(col)
            rank += 1
        bit <<= 1

    # A one-dimensional null space means exactly one free variable, i.e. the
    # secret is unique. More free variables means more measurements are needed.
    free = [c for c in range(n) if c not in pivots]
    if len(free) != 1:
        return None

    secret = [0] * n
    secret[free[0]] = 1
    for i, pivot_col in enumerate(pivots):
        secret[pivot_col] = (packed[i] >> free[0]) & 1
    return "".join(str(b) for b in secret)


def collect_equations(secret, shots=1024):
    """
    Run Simon's circuit and return the distinct non-zero measurement outcomes.

    :param secret: The secret bit string to hide in the oracle.
    :param shots: Number of circuit repetitions.
    :return: List of distinct non-zero measured bit strings.
    """
    return run_simon_circuit(simon_circuit(secret), shots)


if __name__ == "__main__":
    for s in ("11010", "1011", "101", "0110"):
        n = len(s)
        equations = collect_equations(s, shots=4096)
        recovered = recover_secret(equations, n)

        # Every measurement must be orthogonal to the secret; this is the
        # property the quantum circuit is supposed to guarantee.
        orthogonal = all(adotz(y, s) == 0 for y in equations)

        status = "OK " if recovered == s else "FAIL"
        print(
            f"{status} secret={s}  recovered={recovered}  "
            f"equations={len(equations)}  rank={gf2_rank([[int(b) for b in y] for y in equations])}"
            f"  all y.s==0: {orthogonal}"
        )
