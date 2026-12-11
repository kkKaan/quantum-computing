"""
Tests for the LFSR and algebraic attacks.

Berlekamp-Massey used to return connection polynomials that did not
regenerate their input, and both algebraic attacks solved A x = 0 -- a
null-space vector of the coefficients, constants ignored -- while reporting
success.
"""

import itertools
import random

from crypto_applications import LFSRAnalyzer, StreamCipherAnalyzer


def regenerates(poly, length, sequence):
    """Does s[i] = c[1] s[i-1] ^ ... ^ c[L] s[i-L] hold for every i >= L?"""
    return all(
        sequence[i] == sum(poly[j] & sequence[i - j] for j in range(1, length + 1)) & 1
        for i in range(length, len(sequence))
    )


def linear_complexity(sequence):
    """The length of the shortest LFSR that generates ``sequence``, by brute force."""
    for length in range(len(sequence) + 1):
        taps_of_this_length = itertools.product((0, 1), repeat=length)
        if any(regenerates((1, *taps), length, sequence) for taps in taps_of_this_length):
            return length
    raise AssertionError("an LFSR as long as the sequence always generates it")


def satisfies(equations, constants, solution):
    x = [int(bit) for bit in solution]
    return all(sum(a & b for a, b in zip(row, x)) & 1 == c for row, c in zip(equations, constants))


def test_berlekamp_massey_on_two_bits():
    """[1, 0] needs s[1] = 0 * s[0]: length 1, c = 1 + 0x. It used to return 1 + x."""
    poly, length, _ = LFSRAnalyzer(1).berlekamp_massey_bitwise([1, 0])
    assert (poly, length) == ([1, 0], 1)


def test_berlekamp_massey_finds_the_shortest_lfsr_for_every_short_sequence():
    analyzer = LFSRAnalyzer(8)
    for n in range(1, 9):
        for bits in itertools.product((0, 1), repeat=n):
            sequence = list(bits)
            poly, length, _ = analyzer.berlekamp_massey_bitwise(sequence)
            assert length == linear_complexity(sequence), sequence
            assert len(poly) == length + 1 and poly[0] == 1, sequence
            assert regenerates(poly, length, sequence), sequence


def test_berlekamp_massey_recovers_a_maximal_length_lfsr():
    """s[i] = s[i-3] ^ s[i-5]: x^5 + x^2 + 1 is primitive, so the period is 31."""
    sequence = [1, 0, 0, 1, 1]
    while len(sequence) < 62:
        sequence.append(sequence[-3] ^ sequence[-5])
    poly, length, _ = LFSRAnalyzer(5).berlekamp_massey_bitwise(sequence)
    assert (poly, length) == ([1, 0, 0, 1, 0, 1], 5)


def test_algebraic_attack_respects_the_constants():
    """x0 + x1 = 1, x1 + x2 = 0. The null-space answer 111 gives 0, 0."""
    equations, constants = [[1, 1, 0], [0, 1, 1]], [1, 0]
    solution, success, _ = StreamCipherAnalyzer().algebraic_attack_bitwise(equations, constants)
    assert success
    assert satisfies(equations, constants, solution)


def test_algebraic_attack_reports_an_inconsistent_system():
    solution, success, _ = StreamCipherAnalyzer().algebraic_attack_bitwise([[1, 1], [1, 1]], [1, 0])
    assert (solution, success) == (None, False)


def test_algebraic_attack_recovers_a_planted_key():
    rng = random.Random(3)
    n = 24
    key = [rng.getrandbits(1) for _ in range(n)]
    equations = [[rng.getrandbits(1) for _ in range(n)] for _ in range(3 * n)]
    constants = [sum(a & k for a, k in zip(row, key)) & 1 for row in equations]
    solution, success, _ = StreamCipherAnalyzer().algebraic_attack_bitwise(equations, constants)
    assert success
    assert [int(bit) for bit in solution] == key


def test_guess_and_determine_keeps_only_guesses_the_equations_allow():
    rng = random.Random(4)
    n = 6
    key = [rng.getrandbits(1) for _ in range(n)]
    rows = [[rng.getrandbits(1) for _ in range(n)] for _ in range(n)]
    constants = [sum(a & k for a, k in zip(row, key)) & 1 for row in rows]
    equations = [row + [c] for row, c in zip(rows, constants)]
    guess_positions = [1, 4]

    solutions, _ = StreamCipherAnalyzer().guess_and_determine_attack_bitwise(equations, {}, guess_positions)

    for guess_bits, solution in solutions:
        assert [int(solution[p]) for p in guess_positions] == guess_bits
        assert satisfies(rows, constants, solution), f"guess {guess_bits} gave a non-solution"
    every_solution = [x for x in itertools.product((0, 1), repeat=n) if satisfies(rows, constants, x)]
    allowed = {tuple(x[p] for p in guess_positions) for x in every_solution}
    assert {tuple(guess_bits) for guess_bits, _ in solutions} == allowed
    assert tuple(key[p] for p in guess_positions) in allowed
