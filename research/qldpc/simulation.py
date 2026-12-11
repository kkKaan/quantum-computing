"""
Monte Carlo estimation of logical error rates.

The quantity that matters is the *logical* error rate, not the fraction of
syndromes a decoder reproduces. A decoder that always returns a
syndrome-consistent correction can still fail every time by consistently
choosing the wrong coset.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from codes import CSSCode


def stable_seed(*parts: object) -> int:
    """A seed derived from ``parts`` that is the same in every Python process.

    ``hash()`` will not do: string hashes are salted per process
    (PYTHONHASHSEED), so a seed built from one changes on every run and the
    numbers it produces cannot be reproduced.
    """
    return zlib.crc32("|".join(repr(part) for part in parts).encode())


@dataclass
class TrialResult:
    """Aggregate outcome of a Monte Carlo run.

    Attributes:
        trials: Number of samples.
        logical_errors: Samples where the residual was a logical operator.
        syndrome_failures: Samples where the correction did not even reproduce
            the syndrome. These are a strict subset of the logical errors.
        osd_invocations: How often BP failed and OSD was needed.
        seconds: Wall-clock time for the run.
    """

    trials: int
    logical_errors: int
    syndrome_failures: int
    osd_invocations: int
    seconds: float

    @property
    def logical_error_rate(self) -> float:
        return self.logical_errors / self.trials if self.trials else 0.0

    @property
    def stderr(self) -> float:
        """Standard error of the logical error rate, for honest error bars."""
        if not self.trials:
            return 0.0
        p = self.logical_error_rate
        return (p * (1 - p) / self.trials) ** 0.5


def sample_x_errors(n: int, physical_error_rate: float, rng: np.random.Generator) -> np.ndarray:
    """Independent bit-flip noise on n qubits."""
    return (rng.random(n) < physical_error_rate).astype(np.uint8)


def run_trials(
    code: CSSCode,
    decoder,
    physical_error_rate: float,
    trials: int = 500,
    seed: int = 0,
) -> TrialResult:
    """Estimate the logical X error rate of ``decoder`` on ``code``.

    Args:
        code: The CSS code under test.
        decoder: Anything with ``decode(syndrome) -> DecodeResult``, built
            against ``code.hz`` (the checks that detect X errors).
        physical_error_rate: Per-qubit bit-flip probability.
        trials: Number of Monte Carlo samples.
        seed: RNG seed, so a reported number can be reproduced.
    """
    import time

    rng = np.random.default_rng(seed)
    logical = syndrome_failures = osd_used = 0
    start = time.perf_counter()

    for _ in range(trials):
        error = sample_x_errors(code.n, physical_error_rate, rng)
        syndrome = code.syndrome_z(error)

        result = decoder.decode(syndrome)
        correction = np.asarray(result.correction, dtype=np.uint8)
        osd_used += bool(getattr(result, "used_osd", False))

        residual = (error ^ correction) & 1
        if ((code.hz @ residual) & 1).any():
            syndrome_failures += 1
        if code.is_logical_x_error(residual):
            logical += 1

    return TrialResult(
        trials=trials,
        logical_errors=logical,
        syndrome_failures=syndrome_failures,
        osd_invocations=osd_used,
        seconds=time.perf_counter() - start,
    )
