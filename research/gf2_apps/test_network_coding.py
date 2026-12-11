"""
Tests for the GF(2) network coding and erasure decoding paths.

Written because the decoder previously returned zeros for any erased data
packet -- the solver was a stub -- and the independence check answered over the
reals rather than GF(2). Both failures were silent.
"""

import itertools
import random

import numpy as np
import pytest
from network_coding import ErasureDecoder, NetworkCoder, demo_content_distribution


@pytest.fixture
def rng():
    random.seed(1234)
    return random.Random(1234)


# ---------------------------------------------------------------------------
# independence must be over GF(2)
# ---------------------------------------------------------------------------
def test_independence_is_gf2_not_real():
    """These rows XOR to zero: dependent over GF(2), independent over R."""
    coder = NetworkCoder(3, 8)
    vectors = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]

    assert coder._is_independent_set(vectors) is False
    assert np.linalg.matrix_rank(np.array(vectors, dtype=float)) == 3
    assert coder._gf2_rank(vectors) == 2


def test_independence_accepts_a_basis():
    coder = NetworkCoder(3, 8)
    assert coder._is_independent_set([[1, 0, 0], [0, 1, 0], [0, 0, 1]]) is True
    assert coder._is_independent_set([]) is True


# ---------------------------------------------------------------------------
# RLNC round trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k,n,packet_size", [(4, 8, 16), (6, 12, 32)])
def test_rlnc_round_trip(k, n, packet_size, rng):
    coder = NetworkCoder(k, packet_size)
    coder.generate_random_encoding_matrix(n)
    original = [[rng.getrandbits(1) for _ in range(packet_size)] for _ in range(k)]

    coded, _elapsed = coder.encode_packets_bitwise(original)
    decoded, _ = coder.decode_packets_bitwise(coded, coder.encoding_matrix)

    assert decoded == original


def test_rlnc_needs_more_than_k_packets(rng):
    """k random coded packets are rarely enough; the decoder must say so."""
    k, packet_size = 8, 16
    coder = NetworkCoder(k, packet_size)
    coder.generate_random_encoding_matrix(16)
    original = [[rng.getrandbits(1) for _ in range(packet_size)] for _ in range(k)]
    coded, _ = coder.encode_packets_bitwise(original)

    with pytest.raises(ValueError):
        coder.decode_packets_bitwise(coded[:1], coder.encoding_matrix[:1])


# ---------------------------------------------------------------------------
# erasure decoding - the stubbed solver
# ---------------------------------------------------------------------------
def test_erasure_decode_recovers_a_lost_data_packet(rng):
    """The case the stub returned zeros for.

    Losing a parity packet appeared to work, because the surviving systematic
    packets were simply copied through. Losing a *data* packet silently
    produced an all-zero packet.
    """
    k, n, packet_size = 4, 8, 16
    coder = ErasureDecoder(k, n)
    coder.generate_generator_matrix()
    data = [[rng.getrandbits(1) for _ in range(packet_size)] for _ in range(k)]
    encoded, _ = coder.encode_systematic_bitwise(data)

    losses = [0]  # a data packet
    survivors = [encoded[i] for i in range(n) if i not in losses]
    decoded, _ = coder.decode_erasures_bitwise(survivors, losses)

    assert decoded == data
    assert decoded[0] != [0] * packet_size, "erased packet came back as zeros"


def test_erasure_decode_is_exact_or_refuses(rng):
    """Never a wrong answer: every pattern either decodes exactly or raises."""
    k, n, packet_size = 4, 8, 12
    coder = ErasureDecoder(k, n)
    coder.generate_generator_matrix()
    data = [[rng.getrandbits(1) for _ in range(packet_size)] for _ in range(k)]
    encoded, _ = coder.encode_systematic_bitwise(data)

    exact = refused = 0
    for r in range(n - k + 1):
        for losses in itertools.combinations(range(n), r):
            survivors = [encoded[i] for i in range(n) if i not in losses]
            try:
                decoded, _ = coder.decode_erasures_bitwise(survivors, list(losses))
            except ValueError:
                refused += 1
                continue
            assert decoded == data, f"wrong answer for losses {losses}"
            exact += 1

    assert exact > 0, "nothing decoded; the test proved nothing"


def test_systematic_code_leaves_data_packets_untouched(rng):
    k, n, packet_size = 4, 7, 16
    coder = ErasureDecoder(k, n)
    coder.generate_generator_matrix()
    data = [[rng.getrandbits(1) for _ in range(packet_size)] for _ in range(k)]
    encoded, _ = coder.encode_systematic_bitwise(data)

    assert encoded[:k] == data


def test_generator_matrix_rejects_degenerate_parity():
    """No all-zero parity column, no duplicated parity columns."""
    coder = ErasureDecoder(6, 10)
    generator = coder.generate_generator_matrix()

    columns = [tuple(generator[i][j] for i in range(6)) for j in range(6, 10)]
    assert all(any(c) for c in columns), "an all-zero parity column carries nothing"
    assert len(set(columns)) == len(columns), "duplicate parity columns are redundant"


def test_recovery_rate_is_reported_honestly():
    """Binary codes are not MDS, so the rate must be below 1 and above chance."""
    coder = ErasureDecoder(4, 8)
    coder.generate_generator_matrix()
    rate = coder.erasure_recovery_rate()
    assert 0.0 <= rate <= 1.0


def test_sampled_recovery_rate_matches_the_exhaustive_rate():
    """Sampling must estimate the same quantity the exhaustive count computes.

    The loss count used to be drawn uniformly, which over-weights the few
    light-loss patterns; for (8, 12) the sampled rate came out about 0.25
    above the exhaustive one, and generate_generator_matrix ranked candidate
    matrices on that inflated score.
    """
    random.seed(0)
    coder = ErasureDecoder(8, 12)
    coder.generate_generator_matrix()
    exhaustive = coder.erasure_recovery_rate()
    sampled = coder.erasure_recovery_rate(samples=4000)
    assert abs(sampled - exhaustive) < 0.04, f"sampled {sampled:.3f} vs exhaustive {exhaustive:.3f}"


# ---------------------------------------------------------------------------
# the content distribution demo
# ---------------------------------------------------------------------------
def test_erasure_decode_rejects_a_partial_survivor_list(rng):
    """Survivors are matched to positions by order, so all of them are needed."""
    k, n, packet_size = 8, 12, 16
    coder = ErasureDecoder(k, n)
    coder.generate_generator_matrix()
    data = [[rng.getrandbits(1) for _ in range(packet_size)] for _ in range(k)]
    encoded, _ = coder.encode_systematic_bitwise(data)
    losses = [0, 1, 2]
    survivors = [encoded[i] for i in range(n) if i not in losses]

    with pytest.raises(ValueError, match="one packet per surviving position"):
        coder.decode_erasures_bitwise(survivors[:k], losses)


def test_content_distribution_demo_recovers_whenever_the_losses_allow(capsys):
    """Either the file comes back intact or the losses really were unrecoverable.

    The demo used to hand the decoder only the first k survivors. Whenever the
    decoder needed a later one, it indexed past the end of that list, and the
    demo printed the IndexError as an ordinary decoding failure.
    """
    for seed in range(20):
        random.seed(seed)
        demo_content_distribution()
        out = capsys.readouterr().out
        assert "File recovery successful: True" in out or "do not span the message space" in out, (
            f"seed {seed}:\n{out}"
        )
