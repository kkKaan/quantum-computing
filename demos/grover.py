"""
Grover's algorithm: amplitude amplification for one or more marked states.

Runs on the local Aer simulator by default and checks that the marked states
really are the most likely outcomes. Pass --hardware to submit to IBM Quantum
instead; that path needs credentials and is not exercised by the tests.
"""

import argparse
import math

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import MCMTGate, ZGate, grover_operator
from qiskit_aer import AerSimulator


def grover_oracle(marked_states):
    """Build a Grover oracle for one or more marked states.

    All marked states must have the same number of bits.

    :param marked_states: A bit string, or a list of them.
    :return: QuantumCircuit that phase-flips the marked states.
    """
    if not isinstance(marked_states, list):
        marked_states = [marked_states]

    widths = {len(s) for s in marked_states}
    if len(widths) != 1:
        raise ValueError(f"marked states must all be the same width, got {sorted(widths)}")
    num_qubits = widths.pop()

    qc = QuantumCircuit(num_qubits)
    for target in marked_states:
        # Reverse to match Qiskit's little-endian bit ordering.
        rev_target = target[::-1]
        zero_inds = [i for i, bit in enumerate(rev_target) if bit == "0"]
        # Open-controlled multi-controlled Z: X on the zero positions, MCZ, X back.
        if zero_inds:
            qc.x(zero_inds)
        # MCMTGate replaces MCMT, which is deprecated in Qiskit 2.x.
        qc.append(MCMTGate(ZGate(), num_qubits - 1, 1), range(num_qubits))
        if zero_inds:
            qc.x(zero_inds)
    return qc


def optimal_iterations(num_qubits, num_marked):
    """Number of Grover iterations that maximises the marked-state amplitude.

    The uniform start state makes angle theta = asin(sqrt(M/N)) with the
    unmarked subspace, and k iterations leave probability sin((2k+1) theta)**2
    on the marked states. The best k is the integer nearest pi/(4 theta) - 1/2.
    That is 0 once more than half of the states are marked: the uniform
    start is already the best there is, and a single iteration would rotate
    past the marked states. Forcing at least one iteration made marking 3 of 4
    states yield the unmarked one on every shot.
    """
    theta = math.asin(math.sqrt(num_marked / 2**num_qubits))
    return max(0, round(math.pi / (4 * theta) - 0.5))


def build_grover_circuit(marked_states):
    """Full Grover circuit: uniform superposition, amplification, measurement."""
    if not isinstance(marked_states, list):
        marked_states = [marked_states]

    oracle = grover_oracle(marked_states)
    # grover_operator() is the function form; the GroverOperator class is
    # deprecated as of Qiskit 2.1 and goes away in 3.0.
    grover_op = grover_operator(oracle)
    iterations = optimal_iterations(grover_op.num_qubits, len(marked_states))

    qc = QuantumCircuit(grover_op.num_qubits)
    qc.h(range(grover_op.num_qubits))
    qc.compose(grover_op.power(iterations), inplace=True)
    qc.measure_all()
    return qc, iterations


def run_local(marked_states, shots=4096):
    """Simulate the circuit and return measurement counts."""
    qc, _ = build_grover_circuit(marked_states)
    simulator = AerSimulator()
    result = simulator.run(transpile(qc, simulator), shots=shots).result()
    return result.get_counts()


def run_hardware(marked_states, shots=4096):  # pragma: no cover - needs credentials
    """Submit to IBM Quantum.

    Requires credentials saved via QiskitRuntimeService.save_account(...). The
    old channel name "ibm_quantum" and its auth endpoint were retired; current
    releases use "ibm_quantum_platform".
    """
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session

    service = QiskitRuntimeService(channel="ibm_quantum_platform")
    backend = service.least_busy(operational=True, simulator=False)

    qc, _ = build_grover_circuit(marked_states)
    with Session(backend=backend) as session:
        sampler = SamplerV2(mode=session)
        job = sampler.run([transpile(qc, backend)], shots=shots)
        return job.result()[0].data.meas.get_counts()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marked", nargs="+", default=["100001"], help="marked bit strings")
    parser.add_argument("--shots", type=int, default=4096)
    parser.add_argument(
        "--hardware", action="store_true", help="submit to IBM Quantum instead of simulating"
    )
    args = parser.parse_args()

    counts = (
        run_hardware(args.marked, args.shots)
        if args.hardware
        else run_local(args.marked, args.shots)
    )

    qc, iterations = build_grover_circuit(args.marked)
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    total = sum(counts.values())

    print(f"qubits={qc.num_qubits}  marked={args.marked}  iterations={iterations}")
    print("top outcomes:")
    for state, count in ranked[:5]:
        flag = " <- marked" if state in args.marked else ""
        print(f"  {state}  {count:6d}  {count / total:6.1%}{flag}")

    hit = sum(counts.get(s, 0) for s in args.marked) / total
    print(f"\nprobability mass on marked states: {hit:.1%}  (uniform would be "
          f"{len(args.marked) / 2**qc.num_qubits:.1%})")
