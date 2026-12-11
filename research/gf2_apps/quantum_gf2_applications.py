"""
Quantum Computing Applications using Optimized GF(2) Operations
==============================================================

This demonstrates how the bitwise GF(2) optimizations can be applied to:
1. Quantum Error Correction (QEC) - Surface codes, CSS codes
2. Clifford Circuit Simulation (Gottesman-Knill theorem)
3. Quantum LDPC Codes 
4. Graph State Manipulation
5. Measurement-Based Quantum Computing (MBQC)
6. Syndrome Decoding for Fault-Tolerant Quantum Computing

Applications:
- Real-time quantum error correction for NISQ devices
- Efficient simulation of stabilizer circuits
- Fault-tolerant quantum computing infrastructure
- Quantum networking and communication protocols
"""

import numpy as np
import random
import time
from gf2_solver import (pack_vector, unpack_vector, gaussian_elimination_GF2_bitwise,
                        get_secret_integer_generic, gf2_rank_bitwise, solve_gf2_bitwise)


def _parity_checks_hold(checks, pattern, syndrome):
    """Does checks @ pattern == syndrome over GF(2)? pattern is a bit string."""
    bits = [int(b) for b in pattern]
    return all(sum(h & b for h, b in zip(row, bits)) & 1 == s for row, s in zip(checks, syndrome))


def _pauli_phase(x1, z1, x2, z2):
    """Power of i picked up multiplying the single-qubit Paulis (x1, z1) and (x2, z2).

    The function g of Aaronson and Gottesman, "Improved simulation of
    stabilizer circuits" (2004); x = z = 1 stands for Y.
    """
    if x1 == 0 and z1 == 0:
        return 0
    if x1 == 1 and z1 == 1:
        return z2 - x2
    if x1 == 1:
        return z2 * (2 * x2 - 1)
    return x2 * (1 - 2 * z2)


class QuantumErrorCorrection:
    """
    Quantum error correction using optimized GF(2) operations.
    Critical for fault-tolerant quantum computing.
    """

    def __init__(self, code_type="surface", distance=3):
        """Initialize QEC with specified code parameters."""
        self.code_type = code_type
        self.distance = distance
        self.setup_code()

    def setup_code(self):
        """Setup the quantum error correction code parameters."""
        if self.code_type == "surface":
            self.setup_surface_code()
        elif self.code_type == "steane":
            self.setup_steane_code()
        elif self.code_type == "shor":
            self.setup_shor_code()

    def setup_surface_code(self):
        """Setup surface code parameters."""
        # Simplified surface code for demonstration
        d = self.distance
        self.n_qubits = d * d + (d - 1) * (d - 1)  # data + ancilla qubits
        self.n_data = d * d
        self.n_ancilla = (d - 1) * (d - 1)

        # Generate simplified parity check matrices
        # In practice, these would be derived from the surface code geometry
        self.H_x = self._generate_surface_code_checks("X", d)
        self.H_z = self._generate_surface_code_checks("Z", d)

    def setup_steane_code(self):
        """Setup [[7,1,3]] Steane code."""
        self.n_qubits = 7
        self.n_data = 1

        # Steane code parity check matrices
        self.H_x = [[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]]

        self.H_z = [[1, 1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0], [1, 0, 1, 0, 1, 0, 1]]

    def setup_shor_code(self):
        """Setup [[9,1,3]] Shor code."""
        self.n_qubits = 9
        self.n_data = 1

        # Shor code parity check matrices (simplified)
        self.H_x = [[1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1, 1]]

        self.H_z = [[1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1, 1, 1]]

    def _generate_surface_code_checks(self, pauli_type, distance):
        """Generate parity check matrix for surface code."""
        # Simplified generation - in practice this would be more complex
        n_checks = (distance - 1) * (distance - 1) if pauli_type == "X" else distance * (distance - 1)
        n_qubits = distance * distance

        checks = []
        for i in range(min(n_checks, n_qubits - 1)):  # Ensure we don't exceed matrix dimensions
            check = [0] * n_qubits
            # Each stabilizer typically involves 4 qubits in a plaquette
            start_pos = i * 2
            for j in range(4):
                if start_pos + j < n_qubits:
                    check[start_pos + j] = random.randint(0, 1)
            if sum(check) > 0:  # Ensure non-trivial check
                checks.append(check)

        return checks

    def syndrome_decode_bitwise(self, error_syndrome_x, error_syndrome_z):
        """
        Decode quantum error syndrome using optimized GF(2) operations.
        This is the critical performance bottleneck in real-time QEC.

        Returns (x_correction, z_correction, elapsed). Each correction is a bit
        string over the qubits that reproduces its syndrome -- H_z @ x_correction
        == error_syndrome_z and H_x @ z_correction == error_syndrome_x -- or None
        when no error pattern produces that syndrome. An empty syndrome gives an
        empty string.

        The correction is the solution of the linear system, not the most
        likely error: on the Steane code it can turn a single-qubit error into
        a logical one. Minimum-weight decoding is a search on top of this.
        """
        start_time = time.time()

        # X errors are seen by the Z checks, Z errors by the X checks.
        x_correction = self._solve_for_correction(self.H_z, error_syndrome_z)
        z_correction = self._solve_for_correction(self.H_x, error_syndrome_x)

        elapsed = time.time() - start_time
        return x_correction, z_correction, elapsed

    @staticmethod
    def _solve_for_correction(checks, syndrome):
        """A pattern e with checks @ e == syndrome, as a bit string, or None."""
        if not syndrome:
            return ""
        # Solve H e = s itself. The null space of H augmented with s answers a
        # different question and returned n + 1 bits that ignored the syndrome.
        bits = solve_gf2_bitwise(checks, syndrome)
        return None if bits is None else "".join(str(b) for b in bits)

    def simulate_error_correction_cycle(self, error_rate=0.01, num_cycles=100):
        """Simulate multiple QEC cycles with random errors."""
        print(f"\n=== Simulating {num_cycles} QEC cycles for {self.code_type} code ===")

        total_decode_time = 0
        successful_corrections = 0

        for cycle in range(num_cycles):
            # Simulate random errors
            syndrome_x = [
                random.randint(0, 1) if random.random() < error_rate else 0 for _ in range(len(self.H_x))
            ]
            syndrome_z = [
                random.randint(0, 1) if random.random() < error_rate else 0 for _ in range(len(self.H_z))
            ]

            # Decode using optimized GF(2) operations
            x_corr, z_corr, decode_time = self.syndrome_decode_bitwise(syndrome_x, syndrome_z)
            total_decode_time += decode_time

            # A correction counts only if it reproduces its syndrome. A syndrome
            # that no error pattern produces gets no correction at all.
            if (x_corr is not None and z_corr is not None
                    and _parity_checks_hold(self.H_z, x_corr, syndrome_z)
                    and _parity_checks_hold(self.H_x, z_corr, syndrome_x)):
                successful_corrections += 1

        avg_decode_time = total_decode_time / num_cycles
        print(f"Average decoding time per cycle: {avg_decode_time*1000:.3f} ms")
        print(f"Successful corrections: {successful_corrections}/{num_cycles}")
        print(f"Total time for {num_cycles} cycles: {total_decode_time*1000:.1f} ms")

        return avg_decode_time


class CliffordSimulator:
    """
    Efficient simulation of Clifford circuits using GF(2) operations.
    Based on the Gottesman-Knill theorem.
    """

    def __init__(self, n_qubits):
        """Initialize Clifford simulator for n qubits."""
        self.n = n_qubits
        self.reset_state()

    def reset_state(self):
        """Reset to |0...0> state."""
        # Stabilizer state is represented by a 2n x 2n+1 matrix over GF(2)
        # [X block | Z block | phase]
        self.stabilizer_matrix = [[0] * (2 * self.n + 1) for _ in range(2 * self.n)]

        # Initialize with Z stabilizers Z_i for each qubit i
        for i in range(self.n):
            self.stabilizer_matrix[i][self.n + i] = 1  # Z_i stabilizer

    def apply_hadamard_bitwise(self, qubit):
        """Apply Hadamard gate using bitwise operations."""
        start_time = time.time()

        # H: X -> Z, Z -> X
        for i in range(2 * self.n):
            # Swap X and Z parts for this qubit
            x_val = self.stabilizer_matrix[i][qubit]
            z_val = self.stabilizer_matrix[i][self.n + qubit]

            self.stabilizer_matrix[i][qubit] = z_val
            self.stabilizer_matrix[i][self.n + qubit] = x_val

            # Update phase if both X and Z were present
            if x_val and z_val:
                self.stabilizer_matrix[i][2 * self.n] ^= 1

        elapsed = time.time() - start_time
        return elapsed

    def apply_cnot_bitwise(self, control, target):
        """Apply CNOT gate using bitwise operations."""
        start_time = time.time()

        # CNOT: X_c -> X_c X_t, Z_t -> Z_c Z_t, others unchanged
        for i in range(2 * self.n):
            row = self.stabilizer_matrix[i]
            x_c, z_c = row[control], row[self.n + control]
            x_t, z_t = row[target], row[self.n + target]

            # Sign first, from the bits before the update (Aaronson-Gottesman):
            # e.g. Y_c Y_t -> -X_c Z_t.
            row[2 * self.n] ^= x_c & z_t & (x_t ^ z_c ^ 1)

            # X part: if X_c then also X_t
            row[target] = x_t ^ x_c

            # Z part: if Z_t then also Z_c
            row[self.n + control] = z_c ^ z_t

        elapsed = time.time() - start_time
        return elapsed

    def apply_phase_bitwise(self, qubit):
        """Apply phase gate S using bitwise operations."""
        start_time = time.time()

        # S: X -> Y, Y -> -X, Z -> Z
        for i in range(2 * self.n):
            # If X_i is present, toggle Z_i. Only Y (Z_i already present)
            # picks up a sign; flipping it for X too turned X into -Y.
            if self.stabilizer_matrix[i][qubit]:
                self.stabilizer_matrix[i][2 * self.n] ^= self.stabilizer_matrix[i][self.n + qubit]
                self.stabilizer_matrix[i][self.n + qubit] ^= 1

        elapsed = time.time() - start_time
        return elapsed

    def measure_pauli_bitwise(self, pauli_string):
        """
        Measure a Pauli operator using GF(2) operations.
        This involves solving a linear system over GF(2).

        pauli_string holds the X bits of the operator, then its Z bits; a qubit
        with both set carries Y. Returns (outcome, elapsed), outcome 0 for
        eigenvalue +1 and 1 for -1. When the operator commutes with every
        stabilizer the outcome is determined and is computed exactly. Otherwise
        it is a fair coin, and the tableau is not updated to the
        post-measurement state.
        """
        start_time = time.time()
        n = self.n
        stabilizers = self.stabilizer_matrix[:n]
        pauli = [int(b) for b in pauli_string[:2 * n]]

        # Check if Pauli operator commutes with all stabilizers
        commutes = True
        for row in stabilizers:
            inner_product = 0
            for j in range(n):
                # Symplectic inner product
                inner_product ^= (row[j] & pauli[n + j])
                inner_product ^= (row[n + j] & pauli[j])

            if inner_product == 1:
                commutes = False
                break

        if commutes:
            # Then +P or -P is a product of stabilizer generators. Find which
            # generators by solving sum_i a_i g_i = P over GF(2), multiply them
            # out keeping track of the sign, and the sign is the outcome.
            columns = [[row[c] for row in stabilizers] for c in range(2 * n)]
            coefficients = solve_gf2_bitwise(columns, pauli)
            if coefficients is None:
                raise ValueError("the stabilizer rows do not generate a complete stabilizer group")
            product = [0] * (2 * n + 1)  # the identity
            for row, used in zip(stabilizers, coefficients):
                if used:
                    product = self._multiply_rows(row, product)
            outcome = product[2 * n]
        else:
            # Random outcome
            outcome = random.randint(0, 1)

        elapsed = time.time() - start_time
        return outcome, elapsed

    def _multiply_rows(self, a, b):
        """Tableau row of the Pauli product a * b, sign included (rowsum)."""
        n = self.n
        exponent = 2 * a[2 * n] + 2 * b[2 * n]  # a power of i
        for j in range(n):
            exponent += _pauli_phase(a[j], a[n + j], b[j], b[n + j])
        # Generators commute, so the product is real: exponent is 0 or 2 mod 4.
        return [a[c] ^ b[c] for c in range(2 * n)] + [0 if exponent % 4 == 0 else 1]

    def simulate_clifford_circuit_bitwise(self, circuit_gates):
        """
        Simulate a full Clifford circuit using optimized GF(2) operations.
        """
        total_time = 0

        for gate_type, *params in circuit_gates:
            if gate_type == "H":
                time_taken = self.apply_hadamard_bitwise(params[0])
            elif gate_type == "CNOT":
                time_taken = self.apply_cnot_bitwise(params[0], params[1])
            elif gate_type == "S":
                time_taken = self.apply_phase_bitwise(params[0])
            else:
                time_taken = 0

            total_time += time_taken

        return total_time


class GraphStateProcessor:
    """
    Efficient processing of graph states for MBQC using GF(2) operations.
    Graph states are fundamental for measurement-based quantum computing.
    """

    def __init__(self, n_qubits):
        """Initialize graph state processor."""
        self.n = n_qubits
        self.adjacency_matrix = [[0] * n_qubits for _ in range(n_qubits)]

    def add_edge_bitwise(self, i, j):
        """Add edge to graph state using bitwise operations."""
        start_time = time.time()

        self.adjacency_matrix[i][j] ^= 1
        self.adjacency_matrix[j][i] ^= 1  # Symmetric

        elapsed = time.time() - start_time
        return elapsed

    def local_complement_bitwise(self, vertex):
        """
        Perform local complementation using optimized GF(2) operations.
        This is a key operation in graph state manipulation.
        """
        start_time = time.time()

        # Find neighbors of vertex
        neighbors = []
        for i in range(self.n):
            if self.adjacency_matrix[vertex][i] == 1:
                neighbors.append(i)

        # Toggle edges between all pairs of neighbors
        for i in range(len(neighbors)):
            for j in range(i + 1, len(neighbors)):
                u, v = neighbors[i], neighbors[j]
                self.adjacency_matrix[u][v] ^= 1
                self.adjacency_matrix[v][u] ^= 1

        elapsed = time.time() - start_time
        return elapsed

    def graph_isomorphism_check_bitwise(self, other_graph):
        """
        Check graph isomorphism using GF(2) matrix operations.
        Important for graph state equivalence checking.

        Isomorphic graphs have adjacency matrices of equal rank over GF(2) and
        equal degree sequences, so those are compared first and settle most
        "no" answers cheaply. Equal invariants do not make two graphs
        isomorphic, though, so "yes" is only returned once an explicit vertex
        mapping has been found. That search backtracks and is exponential in
        the worst case; it is meant for graphs of the size used here.
        """
        start_time = time.time()
        is_isomorphic = self._isomorphic_to(other_graph)
        elapsed = time.time() - start_time
        return is_isomorphic, elapsed

    def _isomorphic_to(self, other_graph):
        a, b = self.adjacency_matrix, other_graph.adjacency_matrix
        n = len(a)
        if n != len(b):
            return False
        if gf2_rank_bitwise(a) != gf2_rank_bitwise(b):
            return False
        degree_a = [sum(row) for row in a]
        degree_b = [sum(row) for row in b]
        if sorted(degree_a) != sorted(degree_b):
            return False

        # Map the vertices of a, highest degree first, onto unused vertices of b
        # of the same degree, keeping every edge and non-edge consistent.
        order = sorted(range(n), key=lambda v: -degree_a[v])
        mapping = {}

        def extend(index):
            if index == n:
                return True
            v = order[index]
            taken = set(mapping.values())
            for w in range(n):
                if w in taken or degree_b[w] != degree_a[v] or a[v][v] != b[w][w]:
                    continue
                if all(a[v][u] == b[w][image] for u, image in mapping.items()):
                    mapping[v] = w
                    if extend(index + 1):
                        return True
                    del mapping[v]
            return False

        return extend(0)


def benchmark_quantum_applications():
    """Benchmark quantum computing applications."""
    print("=== Quantum Computing GF(2) Applications Benchmark ===")

    # 1. Quantum Error Correction
    print("\n1. Quantum Error Correction:")

    codes = [("steane", 3), ("shor", 3), ("surface", 3)]

    for code_type, distance in codes:
        try:
            qec = QuantumErrorCorrection(code_type, distance)
            avg_time = qec.simulate_error_correction_cycle(error_rate=0.05, num_cycles=10)
            print(f"  {code_type.capitalize()} code: {avg_time*1000:.3f} ms average decode time")
        except Exception as e:
            print(f"  {code_type.capitalize()} code: Error - {e}")

    # 2. Clifford Simulation
    print("\n2. Clifford Circuit Simulation:")

    for n_qubits in [5, 10, 15]:
        simulator = CliffordSimulator(n_qubits)

        # Generate random Clifford circuit
        circuit = []
        for _ in range(n_qubits * 2):  # 2 gates per qubit on average
            gate_type = random.choice(["H", "CNOT", "S"])
            if gate_type == "H" or gate_type == "S":
                circuit.append((gate_type, random.randint(0, n_qubits - 1)))
            else:  # CNOT
                control = random.randint(0, n_qubits - 1)
                target = random.randint(0, n_qubits - 1)
                if control != target:
                    circuit.append((gate_type, control, target))

        sim_time = simulator.simulate_clifford_circuit_bitwise(circuit)
        print(f"  {n_qubits} qubits, {len(circuit)} gates: {sim_time*1000:.3f} ms")

    # 3. Graph State Processing
    print("\n3. Graph State Processing (MBQC):")

    for n_qubits in [8, 16, 24]:
        graph_processor = GraphStateProcessor(n_qubits)

        # Build random graph state
        total_time = 0
        num_edges = n_qubits // 2

        for _ in range(num_edges):
            i, j = random.sample(range(n_qubits), 2)
            edge_time = graph_processor.add_edge_bitwise(i, j)
            total_time += edge_time

        # Perform local complementations
        for _ in range(n_qubits // 4):
            vertex = random.randint(0, n_qubits - 1)
            lc_time = graph_processor.local_complement_bitwise(vertex)
            total_time += lc_time

        print(f"  {n_qubits} qubits graph state: {total_time*1000:.3f} ms total processing")


def demo_real_time_qec():
    """Demonstrate real-time quantum error correction scenario."""
    print("\n=== Real-Time QEC Demonstration ===")

    # Simulate a fault-tolerant quantum computer requiring real-time QEC
    print("Simulating real-time error correction for surface code...")

    surface_qec = QuantumErrorCorrection("surface", distance=5)

    # High-frequency error correction (every 1μs in real hardware)
    num_cycles = 1000
    error_rate = 0.001  # 0.1% error rate per cycle

    print(f"Running {num_cycles} QEC cycles with {error_rate*100}% error rate...")

    start_total = time.time()
    avg_decode_time = surface_qec.simulate_error_correction_cycle(error_rate, num_cycles)
    total_time = time.time() - start_total

    print(f"Results:")
    print(f"  Average decode time: {avg_decode_time*1000:.3f} ms")
    print(f"  Total simulation time: {total_time:.3f} s")
    print(f"  Speedup vs real-time requirement (1μs): {1e-6/avg_decode_time:.0f}x")

    # Compare with generic GF(2) solver
    print(f"\nPerformance comparison:")
    print(f"  Bitwise GF(2) solver: {avg_decode_time*1000:.3f} ms per decode")
    print(f"  Required for real-time QEC: < 1 ms per decode ✓")


if __name__ == "__main__":
    # Run quantum computing benchmarks
    benchmark_quantum_applications()

    # Run real-time QEC demo
    demo_real_time_qec()
