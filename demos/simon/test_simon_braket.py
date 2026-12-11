"""
Tests for the Amazon Braket versions of Simon's algorithm.

Skipped unless amazon-braket-sdk is installed. They cover four failures:
simon_amazon.py row-reduced over the rationals and printed 0...0 as the
secret; simon_amazon_test.py chose equations that were independent over the
reals but not over GF(2), and never imported the module that registers
Circuit.simons_oracle; and large_matrix_benchmark.py built its "nullity 1"
test matrices with a rank count that skipped the elimination.
"""

import importlib.util
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from simon import gf2_rank

HERE = Path(__file__).resolve().parent

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("braket") is None, reason="amazon-braket-sdk is not installed"
)


@pytest.fixture(scope="module")
def amazon_test():
    import simon_amazon_test

    return simon_amazon_test


def test_independence_is_checked_over_gf2(amazon_test):
    """These rows XOR to zero: dependent over GF(2), independent over the reals."""
    assert amazon_test.is_independent_set([[1, 1, 0], [0, 1, 1], [1, 0, 1]]) is False
    assert amazon_test.is_independent_set([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) is True


def test_selected_equations_determine_the_secret(amazon_test):
    """The script's selection of n - 1 equations, replayed on ideal measurements."""
    secret = "1011010011110"
    n = len(secret)
    secret_bits = [int(bit) for bit in secret]
    rng = random.Random(8)
    for _ in range(100):
        samples = []
        while len(samples) < 4 * n:
            y = [rng.getrandbits(1) for _ in range(n)]
            if any(y) and sum(a & b for a, b in zip(y, secret_bits)) % 2 == 0:
                samples.append(y)
        selected = []
        for vector in samples:
            if len(selected) >= n - 1:
                break
            if amazon_test.is_independent_set(selected + [vector]):
                selected.append(vector)
        assert len(selected) == n - 1
        assert amazon_test.get_secret_integer_bitwise(selected)[0] == secret


def test_the_script_registers_the_oracle_it_uses():
    """circ.simons_oracle exists only once simons_utils has been imported."""
    code = "import simon_amazon_test; from braket.circuits import Circuit; Circuit().simons_oracle('101')"
    subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, check=True)


def test_benchmark_matrices_have_nullity_one():
    pytest.importorskip("matplotlib")
    import large_matrix_benchmark

    random.seed(3)
    for n in (10, 20, 40):
        for _ in range(20):
            matrix = large_matrix_benchmark.generate_full_rank_binary_matrix(n, rank_deficit=1, density=0.5)
            assert gf2_rank(matrix) == n - 1


def test_braket_demo_recovers_its_secret():
    pytest.importorskip("matplotlib")
    result = subprocess.run(
        [sys.executable, "simon_amazon.py"],
        cwd=HERE,
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "We found the correct answer." in result.stdout, result.stdout
