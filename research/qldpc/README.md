# Quantum LDPC decoding over GF(2)

Belief propagation with ordered-statistics post-processing for CSS codes, built
on the [`gf2`](https://pypi.org/project/gf2/) package.

The reason this direction fits: BP on a quantum Tanner graph does not reliably
converge. The four-cycles that CSS commutativity forces into the graph break
BP's independence assumption, and code degeneracy means many distinct errors
share a syndrome. The standard fix is to follow BP with **ordered statistics
decoding**, and OSD is exactly a rank computation plus a linear solve over
GF(2) — which is what `gf2` is for.

## Layout

| file | what it holds |
|---|---|
| `codes.py` | `CSSCode`, hypergraph products, surface codes, logical operators |
| `decoders.py` | min-sum BP, OSD-0, and BP+OSD |
| `simulation.py` | Monte Carlo logical error rates with standard errors |
| `benchmark.py` | comparison against the `ldpc` reference package |
| `tests/` | 42 tests, all asserting outcomes |

```bash
pip install gf2 numpy
pip install ldpc            # optional, for the reference comparison
python -m pytest tests/ -q
python benchmark.py --quick
```

## Grading a quantum decoder correctly

The success criterion is **not** `error == correction`. Degenerate codes have
many errors per syndrome, and correcting to a different member of the same
coset is a perfectly good outcome. Decoding succeeds when
`error XOR correction` is a *stabilizer*; it fails when that residual acts as a
logical operator:

```python
residual = (error ^ correction) & 1
failed = code.is_logical_x_error(residual)      # syndrome non-zero, or anticommutes with a Z logical
```

Grading on exact equality systematically understates any decoder, because every
degenerate success is scored as a failure. `tests/test_codes.py` pins this down
directly: products of stabilizers must not count as errors, logical operators
must.

## Validation against the reference

Same codes, same error samples from a shared seed, same grading criterion,
400 trials per point:

| code | n | p | this implementation | `ldpc` reference |
|---|---:|---:|---|---|
| surface d=3 | 13 | 0.03 | 0.035 ± 0.013 | 0.030 ± 0.012 |
| surface d=3 | 13 | 0.06 | 0.070 ± 0.018 | 0.050 ± 0.015 |
| surface d=3 | 13 | 0.10 | 0.175 ± 0.027 | 0.165 ± 0.026 |
| surface d=5 | 41 | 0.03 | 0.005 ± 0.005 | 0.000 ± 0.000 |
| surface d=5 | 41 | 0.06 | 0.040 ± 0.014 | 0.060 ± 0.017 |
| surface d=5 | 41 | 0.10 | 0.205 ± 0.029 | 0.190 ± 0.028 |

Every point agrees within error bars. Two sanity signals fall out of the same
table: d=5 beats d=3 at low noise, which is what code distance buys, and the
ordering reverses by p = 0.10, which is the expected behaviour above threshold.

## On speed

`ldpc` is 2–15× faster here, and that gap widens with n. It is a compiled C++
extension; this is Python, NumPy and `gf2`. **That comparison is context, not a
result** — the result is the agreement in the table above.

If you need throughput, use `ldpc`. What this implementation is for is being
readable and modifiable: the OSD information-set selection is a dozen lines you
can change, which is awkward to do in a C++ extension.

## Honest limitations

- **OSD-0 only.** Higher-order OSD searches combinations outside the
  information set and lowers the error rate further; it is not implemented.
- **X errors only.** The simulation applies independent bit-flip noise and
  decodes against `H_z`. Depolarizing noise correlates X and Z, and decoding
  them jointly does better than treating them separately.
- **No circuit-level noise.** Measurement errors and repeated syndrome
  extraction rounds are the difference between a code threshold and a fault
  tolerance threshold. For that use `stim`.
- **Distance is not computed.** Finding the minimum weight of a logical
  operator is NP-hard in general; the code parameters reported are n and k only.

## Where this could go next

1. **OSD-λ / OSD-CS** — the combination-sweep variants. Direct extension of
   `OSDDecoder`, and the place where a lower error rate is available.
2. **Joint X/Z decoding under depolarizing noise** — currently the largest gap
   between this and a realistic model.
3. **Larger hypergraph products.** `toric_style_hgp` builds them; the interesting
   question is how the OSD solve cost scales with n, which is a `gf2` question.
4. **Circuit-level noise via `stim`**, using this as the decoder behind a
   detector error model.
