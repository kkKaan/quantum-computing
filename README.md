# quantum-computing

Quantum algorithm implementations and GF(2) linear algebra applied to quantum
error correction.

The repository is split by the standard each part is held to:

| directory | what it is | standard |
|---|---|---|
| `demos/` | textbook algorithm implementations | correct and runnable; pedagogical, not novel |
| `research/qldpc/` | quantum LDPC decoding over GF(2) | validated against a reference implementation |
| `research/gf2_apps/` | GF(2) applications: network coding, ECC, crypto | correctness-tested |

The GF(2) linear algebra that started here was extracted into a standalone
package, [`gf2`](https://pypi.org/project/gf2/), which the research code now
depends on rather than reimplementing.

## Install

```bash
pip install -r requirements.txt
```

## `research/qldpc` — the active direction

Belief propagation plus ordered-statistics decoding for CSS codes. OSD is a
GF(2) rank computation and linear solve, which is why `gf2` is the right
foundation for it.

Logical error rates agree with the reference `ldpc` package within error bars
across surface codes at several noise levels — see
[`research/qldpc/README.md`](research/qldpc/README.md) for the table, the
grading criterion, and the limitations.

```bash
cd research/qldpc
python -m pytest tests/ -q      # 42 tests
python benchmark.py --quick
```

## `demos/` — textbook algorithms

Simon, Grover, Deutsch-Jozsa, QFT, and the Shor code, on Qiskit 2.x. These are
implementations of known results, kept because they are useful to read and to
run, not because they are new.

```bash
cd demos/simon && python simon.py           # recovers the hidden string
python demos/grover.py                      # amplifies to ~99% on the marked state
```

Some files under `demos/simon/` target other vendors' SDKs and need an optional
dependency that `requirements.txt` does not install:

| file | needs |
|---|---|
| `simon_amazon.py`, `simon_amazon_test.py`, `simons_utils.py`, `large_matrix_benchmark.py`, `Simons_Algorithm.ipynb` | `amazon-braket-sdk` |
| `simon_classiq.py` | `classiq` (commercial SDK, requires an account) |

Everything else runs on the base requirements.

Simon's algorithm recovers the secret from the **null space** of the
measurements. It is not one of the measurements: outcomes satisfy `y · s = 0`,
while `s · s = 1` for any odd-weight `s`, so the secret can never be measured.

## Testing

```bash
python -m pytest research/qldpc/tests demos/simon research/gf2_apps -q
```

Every test asserts an outcome. That is deliberate: the bugs previously in this
repository — a Simon implementation that never recovered its secret, an erasure
decoder that returned zeros for any lost data packet, independence checked over
the reals instead of GF(2) — were all invisible because nothing checked a
result.
