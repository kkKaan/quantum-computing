"""
Compare this BP+OSD implementation against the reference `ldpc` package.

Measurement rules, the same ones benchmarks/README.md in the gf2 repository
sets out:

* Both decoders see the **same error samples**, drawn from a shared seed. A
  logical error rate compared across different noise realisations is not a
  comparison.
* Both run the **same algorithm**: min-sum BP with the same scaling factor,
  schedule, prior and iteration cap, then OSD-0. `ldpc` defaults to unscaled
  min-sum, so its scaling factor is set explicitly from this decoder's.
* Both are graded by the **same criterion**: whether ``error XOR correction``
  acts as a logical operator. Grading on ``error == correction`` counts every
  degenerate success as a failure and flatters nothing.
* Rates are reported with a standard error, so a difference smaller than the
  error bars is not read as a difference.
* Seeds are derived from the code name and error rate with a stable hash and
  recorded in the JSON report, so every number can be reproduced.
* Only the decode calls are timed; grading happens outside the clock.
* The speed column is reported but **not** presented as a contest. `ldpc` is a
  compiled C++ extension; this is pure Python plus NumPy plus the `gf2`
  package. Losing on wall time is the expected outcome and says nothing about
  whether the decoding is right. What the comparison is actually for is
  agreement on the logical error rate.

Run:  python benchmark.py [--trials N] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from codes import CSSCode, surface_code, toric_style_hgp
from decoders import BPOSDDecoder
from simulation import sample_x_errors, stable_seed

try:
    from ldpc.bposd_decoder import BpOsdDecoder

    LDPC_AVAILABLE = True
except ImportError:  # pragma: no cover
    LDPC_AVAILABLE = False


def grade(code: CSSCode, error: np.ndarray, correction: np.ndarray) -> bool:
    """True when the residual is a logical error."""
    return code.is_logical_x_error((error ^ np.asarray(correction, dtype=np.uint8)) & 1)


def make_reference(mine: BPOSDDecoder) -> BpOsdDecoder:
    """The `ldpc` BP+OSD decoder, configured to run the same algorithm as ``mine``.

    Every setting is copied rather than left to `ldpc`'s defaults. In
    particular `ldpc` defaults to unscaled min-sum (a factor of 1.0) while this
    decoder scales by ``ms_scale``; leaving the factor out compares two
    different algorithms, and then a gap between the rates says nothing about
    whether either implementation is right.
    """
    return BpOsdDecoder(
        np.array(mine.h, dtype=np.uint8),
        error_rate=mine.bp.error_rate,
        max_iter=mine.bp.max_iter,
        bp_method="minimum_sum",
        ms_scaling_factor=mine.bp.ms_scale,
        schedule="parallel",
        osd_method="osd_0",
        input_vector_type="syndrome",
    )


def _tally(code: CSSCode, errors: list, syndromes: list, corrections: list, seconds: float) -> dict:
    """Grade a decoder's corrections. Runs after the clock has stopped."""
    failures = inconsistent = 0
    for error, syndrome, correction in zip(errors, syndromes, corrections, strict=True):
        correction = np.asarray(correction, dtype=np.uint8)
        if not np.array_equal((code.hz @ correction) & 1, syndrome):
            inconsistent += 1
        failures += grade(code, error, correction)
    return {"logical_errors": failures, "seconds": seconds, "syndrome_inconsistent": inconsistent}


def run_pair(code: CSSCode, physical_error_rate: float, trials: int, seed: int) -> dict:
    """Run both decoders over identical error samples.

    Only the decode calls are timed. Grading is bookkeeping, not decoding, and
    inside the timed loop it would be charged to both decoders alike, shrinking
    the ratio between a fast decoder and a slow one.
    """
    rng = np.random.default_rng(seed)
    errors = [sample_x_errors(code.n, physical_error_rate, rng) for _ in range(trials)]
    syndromes = [code.syndrome_z(e) for e in errors]

    out: dict[str, dict] = {}

    mine = BPOSDDecoder(code.hz, error_rate=physical_error_rate, max_iter=32)
    start = time.perf_counter()
    results = [mine.decode(syndrome) for syndrome in syndromes]
    seconds = time.perf_counter() - start
    out["gf2-bposd"] = _tally(code, errors, syndromes, [r.correction for r in results], seconds)
    out["gf2-bposd"]["osd_invocations"] = sum(bool(r.used_osd) for r in results)

    if LDPC_AVAILABLE:
        reference = make_reference(mine)
        start = time.perf_counter()
        corrections = [reference.decode(syndrome) for syndrome in syndromes]
        seconds = time.perf_counter() - start
        out["ldpc-bposd"] = _tally(code, errors, syndromes, corrections, seconds)
        out["ldpc-bposd"]["osd_invocations"] = None

    for stats in out.values():
        p = stats["logical_errors"] / trials
        stats["logical_error_rate"] = p
        stats["stderr"] = (p * (1 - p) / trials) ** 0.5
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--json", type=Path, default=Path("benchmark_results.json"))
    args = parser.parse_args()

    codes = [surface_code(3), surface_code(5)]
    rates = [0.03, 0.06, 0.10]
    if not args.quick:
        codes.append(surface_code(7))
        codes.append(toric_style_hgp(4, 5))
        rates = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]

    if not LDPC_AVAILABLE:
        print("note: the `ldpc` package is not installed; running without the reference.\n")

    report = {"trials": args.trials, "results": []}
    header = (
        f"{'code':<16} {'n':>4} {'k':>3} {'p':>6} "
        f"{'gf2-bposd':>18} {'ldpc-bposd':>18} {'time ratio':>11}"
    )
    print(header)
    print("-" * len(header))

    for code in codes:
        for p in rates:
            seed = stable_seed(code.name, p)
            stats = run_pair(code, p, args.trials, seed=seed)
            mine = stats["gf2-bposd"]
            ref = stats.get("ldpc-bposd")

            mine_str = f"{mine['logical_error_rate']:.3f}+/-{mine['stderr']:.3f}"
            ref_str = f"{ref['logical_error_rate']:.3f}+/-{ref['stderr']:.3f}" if ref else "-"
            ratio = f"{mine['seconds'] / ref['seconds']:.0f}x" if ref and ref["seconds"] else "-"
            print(
                f"{code.name:<16} {code.n:>4} {code.k:>3} {p:>6.2f} "
                f"{mine_str:>18} {ref_str:>18} {ratio:>11}"
            )

            report["results"].append(
                {"code": code.name, "n": code.n, "k": code.k, "p": p, "seed": seed, **stats}
            )

    args.json.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {args.json}")
    print(
        "\nThe time ratio is pure Python vs a C++ extension; it is context, not a\n"
        "result. The result is whether the two logical error rates agree."
    )


if __name__ == "__main__":
    main()
