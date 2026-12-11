from braket.circuits import Circuit, circuit
from braket.devices import LocalSimulator
from simon import gf2_rank, recover_secret
from simons_utils import simons_oracle  # noqa: F401 -- registers Circuit.simons_oracle

import matplotlib.pyplot as plt

# %matplotlib inline

# Sets the device to run the circuit on
device = LocalSimulator()

if __name__ == '__main__':
    s = '110001001'
    # Other examples to try:
    # s = '011'
    # s = '00000'
    # s = '1'
    # Generate a random string of random length from 1 to 10:
    # s="".join(str(np.random.randint(2)) for _ in range(np.random.randint(1,10)))
    # print("The secret string is: " + s)

    n = len(s)
    circ = Circuit()

    # Apply Hadamard gates to first n qubits
    circ.h(range(n))

    # Now apply the Oracle for f
    circ.simons_oracle(s)

    # Apply Hadamard gates to the first n qubits
    circ.h(range(n))
    # print(circ)

    task = device.run(circ, shots=4 * n)

    result = task.result()  # results of all qubits (2n), we need to use only the first n qubits

    counts = result.measurement_counts
    # plt.bar(counts.keys(), counts.values())
    # plt.xlabel('bit strings')
    # plt.ylabel('counts')
    # plt.xticks(rotation=90)
    # plt.show()

    new_results = {}
    for bitstring, count in result.measurement_counts.items():
        # Only keep the outcomes on first n qubits
        trunc_bitstring = bitstring[:n]
        # Add the count to that of the of truncated bit string
        new_results[trunc_bitstring] = new_results.get(trunc_bitstring, 0) + count

    plt.bar(new_results.keys(), new_results.values())
    plt.xlabel('bit strings')
    plt.ylabel('counts')
    plt.xticks(rotation=70)
    # plt.show()

    # These new results are independent of the secret string s, and n linearly independent of them
    # can be used to solve for s

    # Classical post-processing to solve for s (from amazon)
    if len(new_results.keys()) < len(s):
        raise Exception('System will be underdetermined. Minimum ' + str(n) + ' bistrings needed, but only ' +
                        str(len(new_results.keys())) + ' returned. Please rerun Simon\'s algorithm.')
    string_list = []

    for key in new_results.keys():
        if key != "0" * n:
            string_list.append([int(c) for c in key])

    # string_list = [[1, 1, 1], [1, 1, 0], [0, 0, 1]]

    print('The result in matrix form is :')
    for a in string_list:
        print(a)  # to show all the bit strings

    ######

    # Each measured y satisfies y . s = 0 (mod 2), so s spans the null space of
    # the measurements over GF(2). This used to row-reduce with sympy's
    # rref(iszerofunc=...), but sympy eliminates integer matrices over the
    # rationals and never calls iszerofunc: measurements of GF(2) rank n - 1
    # came out with full rank, and the answer was always 0...0.
    # The all-zero outcome adds no equation, but keeps n = 1 well defined.
    # Only the zero string is orthogonal to n independent outcomes, and
    # recover_secret returns None while several candidates remain.
    equations = list(new_results)
    result_s = '0' * n if gf2_rank(equations) == n else recover_secret(equations, n)

    # Check whether result_s is equal to initial s:
    print('Secret string: ' + s)
    print('Result string: ' + str(result_s))
    if result_s is None:
        print('The measurements do not determine s yet. Please rerun Simon\'s algorithm.')
    elif result_s == s:
        print('We found the correct answer.')
    else:
        print('Error. The answer is wrong!')

    ######
