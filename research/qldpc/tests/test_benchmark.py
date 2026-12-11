"""
Tests for the benchmark harness.

The README's validation table comes from this harness, so the three ways it
could mislead are tested directly: samples that change from run to run, a
reference decoder that runs a different algorithm, and a clock that also
counts the grading.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import benchmark
from codes import surface_code
from decoders import BPOSDDecoder
from simulation import stable_seed

HERE = Path(benchmark.__file__).resolve().parent


def run_benchmark(tmp_path: Path, hash_salt: str) -> list[tuple]:
    report_path = tmp_path / f"salt-{hash_salt}.json"
    subprocess.run(
        [sys.executable, str(HERE / "benchmark.py"), "--quick", "--trials", "20", "--json", str(report_path)],
        env={**os.environ, "PYTHONHASHSEED": hash_salt},
        capture_output=True,
        check=True,
    )
    report = json.loads(report_path.read_text())
    return [
        (row["code"], row["p"], row["seed"], row["gf2-bposd"]["logical_errors"]) for row in report["results"]
    ]


def test_benchmark_runs_are_reproducible(tmp_path):
    """Two runs draw the same samples, whatever the process's string-hash salt.

    The seeds used to come from ``hash((code.name, p))``, and string hashes
    are salted per process, so every run measured different samples.
    """
    first = run_benchmark(tmp_path, "1")
    assert first == run_benchmark(tmp_path, "2")
    assert all(seed == stable_seed(code, p) for code, p, seed, _ in first)


@pytest.mark.skipif(not benchmark.LDPC_AVAILABLE, reason="the `ldpc` package is not installed")
def test_reference_runs_the_same_algorithm():
    """Every BP setting is copied from this decoder; none is left to `ldpc`'s defaults."""
    mine = BPOSDDecoder(surface_code(3).hz, error_rate=0.07, max_iter=17, ms_scale=0.8)
    reference = benchmark.make_reference(mine)
    assert reference.ms_scaling_factor == pytest.approx(0.8)
    assert reference.max_iter == 17
    assert np.allclose(reference.error_channel, 0.07)
    assert reference.bp_method == "minimum_sum"
    assert reference.schedule == "parallel"
    assert reference.osd_method == "OSD_0"


def test_grading_is_not_timed(monkeypatch):
    """The clock covers decoding only, so slow grading must not show up in it."""
    delay, trials = 0.05, 10

    def slow_grade(code, error, correction):
        time.sleep(delay)
        return False

    monkeypatch.setattr(benchmark, "grade", slow_grade)
    stats = benchmark.run_pair(surface_code(3), 0.05, trials, seed=1)
    for name, decoder_stats in stats.items():
        assert decoder_stats["seconds"] < delay * trials, f"{name} timed its grading"
