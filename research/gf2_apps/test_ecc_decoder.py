"""
Tests for Hamming encoding and syndrome decoding.

The encoder used to write parity into the last r positions, whose columns of
H are not unit vectors, and folded already-written parity into later parity
bits. Half of the Hamming(7, 4) encodings had a non-zero syndrome, so a single
bit flip decoded to the wrong data; the benchmark only timed the decoders, so
nothing noticed.
"""

import itertools
import random

import pytest
from ecc_decoder import HammingCode


def syndrome(code, word):
    return [sum(h & w for h, w in zip(row, word)) & 1 for row in code.H]


def data_of(code, word):
    """The data bits sit at the positions (from 1) that are not powers of two."""
    return [word[pos - 1] for pos in range(1, code.n + 1) if pos & (pos - 1)]


@pytest.mark.parametrize("r", [2, 3, 4, 5])
def test_every_encoding_is_a_codeword(r):
    code = HammingCode(r)
    if code.k <= 11:
        messages = [list(bits) for bits in itertools.product((0, 1), repeat=code.k)]
    else:
        rng = random.Random(r)
        messages = [[rng.getrandbits(1) for _ in range(code.k)] for _ in range(500)]
    for data in messages:
        codeword = code.encode(data)
        assert len(codeword) == code.n
        assert not any(syndrome(code, codeword)), f"{data} encodes to a non-codeword"
        assert data_of(code, codeword) == data


@pytest.mark.parametrize("r", [3, 4])
def test_single_bit_errors_are_corrected(r):
    code = HammingCode(r)
    rng = random.Random(r)
    for _ in range(40):
        data = [rng.getrandbits(1) for _ in range(code.k)]
        codeword = code.encode(data)
        for pos in range(code.n):
            received = codeword[:]
            received[pos] ^= 1
            for decode in (code.syndrome_decode_bitwise, code.syndrome_decode_generic):
                corrected, error_pos, _ = decode(received)
                assert error_pos == pos + 1
                assert corrected == codeword
                assert data_of(code, corrected) == data
