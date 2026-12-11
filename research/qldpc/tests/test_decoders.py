"""
Tests for the BP and OSD decoders.

The load-bearing property is not "the decoder returned something" but that the
correction reproduces the syndrome, and that the residual is a stabilizer
rather than a logical operator. Where the reference `ldpc` package is
installed, the logical error rates are also compared against it.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import LDPC_AVAILABLE, make_reference
from codes import surface_code, toric_style_hgp
from decoders import BeliefPropagationDecoder, BPOSDDecoder, OSDDecoder
from simulation import run_trials, sample_x_errors


@pytest.fixture(scope="module")
def code():
    return surface_code(5)


# ---------------------------------------------------------------------------
# the guarantee OSD provides and BP does not
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", [0.02, 0.05, 0.10, 0.15])
def test_bposd_always_reproduces_the_syndrome(code, p):
    """OSD's whole purpose: a syndrome-consistent answer, every time.

    BP alone can return a hard decision that does not satisfy the parity
    checks. Falling back to an exact GF(2) solve on the most-likely-error
    support removes that failure mode entirely.
    """
    decoder = BPOSDDecoder(code.hz, error_rate=p)
    rng = np.random.default_rng(7)
    for _ in range(60):
        error = sample_x_errors(code.n, p, rng)
        syndrome = code.syndrome_z(error)
        correction = decoder.decode(syndrome).correction
        assert np.array_equal((code.hz @ correction) & 1, syndrome)


def test_zero_syndrome_decodes_to_no_correction(code):
    decoder = BPOSDDecoder(code.hz, error_rate=0.05)
    result = decoder.decode(np.zeros(code.hz.shape[0], dtype=np.uint8))
    assert not result.correction.any()
    assert result.converged


def test_single_qubit_errors_are_corrected_exactly(code):
    """Weight-1 errors are far below the distance; none may become logical."""
    decoder = BPOSDDecoder(code.hz, error_rate=0.05)
    for qubit in range(code.n):
        error = np.zeros(code.n, dtype=np.uint8)
        error[qubit] = 1
        correction = decoder.decode(code.syndrome_z(error)).correction
        residual = (error ^ correction) & 1
        assert not code.is_logical_x_error(residual), f"qubit {qubit} became a logical error"


# ---------------------------------------------------------------------------
# OSD in isolation
# ---------------------------------------------------------------------------
def test_osd_solves_on_the_given_ordering(code):
    osd = OSDDecoder(code.hz)
    rng = np.random.default_rng(11)
    for _ in range(40):
        error = sample_x_errors(code.n, 0.08, rng)
        syndrome = code.syndrome_z(error)
        order = rng.permutation(code.n)
        correction = osd.decode(syndrome, order)
        assert np.array_equal((code.hz @ correction) & 1, syndrome)


def test_osd_support_size_is_the_rank(code):
    """The information set has exactly rank(H) columns, no more."""
    osd = OSDDecoder(code.hz)
    rng = np.random.default_rng(3)
    error = sample_x_errors(code.n, 0.1, rng)
    correction = osd.decode(code.syndrome_z(error), np.arange(code.n))
    assert int(correction.sum()) <= osd.rank


# ---------------------------------------------------------------------------
# BP on its own
# ---------------------------------------------------------------------------
def test_bp_converges_on_easy_syndromes(code):
    """At very low noise BP should mostly succeed without help from OSD."""
    bp = BeliefPropagationDecoder(code.hz, error_rate=0.01, max_iter=32)
    rng = np.random.default_rng(5)
    converged = 0
    for _ in range(60):
        error = sample_x_errors(code.n, 0.01, rng)
        converged += bp.decode(code.syndrome_z(error)).converged
    assert converged >= 45, f"BP converged on only {converged}/60 low-noise syndromes"


def test_weight_one_check_fixes_its_bit():
    """A check on a single bit states that bit's value outright."""
    result = BeliefPropagationDecoder(np.array([[1]]), error_rate=0.1).decode(np.array([1]))
    assert result.converged
    assert result.correction.tolist() == [1]


def test_bp_is_exact_on_a_tree_with_a_weight_one_check():
    """On a cycle-free Tanner graph BP is exact, so it must solve every syndrome.

    This H is invertible, so each syndrome has exactly one solution. A check
    with a single bit used to send a message signed by that bit's own belief,
    which pushed the bit away from the value the check demands; half of these
    syndromes then never converged.
    """
    h = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)
    bp = BeliefPropagationDecoder(h, error_rate=0.1)
    for bits in itertools.product((0, 1), repeat=h.shape[1]):
        error = np.array(bits, dtype=np.uint8)
        result = bp.decode((h @ error) & 1)
        assert result.converged, f"no convergence for error {bits}"
        assert np.array_equal(result.correction, error)


def test_soft_output_is_the_posterior_behind_the_decision(code):
    """OSD ranks qubits by these LLRs, so they must be the ones BP decided from."""
    bp = BeliefPropagationDecoder(code.hz, error_rate=0.08)
    rng = np.random.default_rng(29)
    for _ in range(20):
        llr, result = bp.soft_output(code.syndrome_z(sample_x_errors(code.n, 0.08, rng)))
        assert np.array_equal((llr < 0).astype(np.uint8), result.correction)


# ---------------------------------------------------------------------------
# the code should actually protect
# ---------------------------------------------------------------------------
def test_logical_error_rate_rises_with_noise(code):
    rates = []
    for p in (0.02, 0.06, 0.12):
        decoder = BPOSDDecoder(code.hz, error_rate=p)
        rates.append(run_trials(code, decoder, p, trials=150, seed=2).logical_error_rate)
    assert rates[0] <= rates[1] <= rates[2], f"not monotonic in noise: {rates}"


def test_larger_distance_helps_below_threshold():
    """Below threshold, d=5 must beat d=3. That is what distance buys."""
    p = 0.02
    results = {}
    for distance in (3, 5):
        c = surface_code(distance)
        results[distance] = run_trials(
            c, BPOSDDecoder(c.hz, error_rate=p), p, trials=400, seed=13
        ).logical_error_rate
    assert results[5] <= results[3], f"distance did not help: {results}"


@pytest.mark.parametrize("n1,n2", [(3, 4), (4, 4)])
def test_hypergraph_product_codes_decode(n1, n2):
    code = toric_style_hgp(n1, n2)
    decoder = BPOSDDecoder(code.hz, error_rate=0.04)
    rng = np.random.default_rng(17)
    for _ in range(40):
        error = sample_x_errors(code.n, 0.04, rng)
        syndrome = code.syndrome_z(error)
        assert np.array_equal((code.hz @ decoder.decode(syndrome).correction) & 1, syndrome)


# ---------------------------------------------------------------------------
# against the reference implementation
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not LDPC_AVAILABLE, reason="the `ldpc` package is not installed")
@pytest.mark.parametrize("p", [0.04, 0.08])
def test_agrees_with_the_ldpc_reference(code, p):
    """Same code, same error samples, same algorithm, same grading criterion.

    ``make_reference`` configures `ldpc` to run the algorithm this decoder
    runs, so the two must reach the same verdict sample by sample, not merely
    similar rates on average: comparing two rates within their error bars
    let a decoder with its OSD order reversed pass. The corrections
    themselves may differ where OSD breaks ties between equally reliable
    qubits in another order, so the verdicts are compared, not the
    corrections.
    """
    trials = 300
    rng = np.random.default_rng(23)
    errors = [sample_x_errors(code.n, p, rng) for _ in range(trials)]

    mine = BPOSDDecoder(code.hz, error_rate=p, max_iter=32)
    reference = make_reference(mine)

    disagreements = 0
    for error in errors:
        syndrome = code.syndrome_z(error)
        mine_failed = code.is_logical_x_error((error ^ mine.decode(syndrome).correction) & 1)
        ref_correction = np.asarray(reference.decode(syndrome), dtype=np.uint8)
        disagreements += mine_failed != code.is_logical_x_error((error ^ ref_correction) & 1)

    assert disagreements <= 0.03 * trials, (
        f"p={p}: the two decoders disagree on {disagreements}/{trials} samples"
    )
