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
| `tests/` | 49 tests, all asserting outcomes |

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

Same codes, same error samples, same decoder settings (min-sum BP with the same
scaling factor and iteration cap, then OSD-0), same grading criterion, 400
trials per point. Each point's seed is fixed and recorded in the JSON output,
so `python benchmark.py --quick` reproduces these numbers exactly:

| code | n | p | this implementation | `ldpc` reference |
|---|---:|---:|---|---|
| surface d=3 | 13 | 0.03 | 0.022 ± 0.007 | 0.020 ± 0.007 |
| surface d=3 | 13 | 0.06 | 0.075 ± 0.013 | 0.075 ± 0.013 |
| surface d=3 | 13 | 0.10 | 0.163 ± 0.018 | 0.177 ± 0.019 |
| surface d=5 | 41 | 0.03 | 0.003 ± 0.002 | 0.003 ± 0.002 |
| surface d=5 | 41 | 0.06 | 0.052 ± 0.011 | 0.045 ± 0.010 |
| surface d=5 | 41 | 0.10 | 0.175 ± 0.019 | 0.175 ± 0.019 |

Every point agrees within error bars. Two sanity signals fall out of the same
table: d=5 beats d=3 at low noise, which is what code distance buys, and by
p = 0.10 that advantage is gone, with the two distances level within error
bars, which is the expected behaviour near threshold.

## On speed

`ldpc` decodes roughly 100–300× faster here: 105–280× in the run behind the
table, and the gap widens with n and with p. Only decoding is timed; sampling
the errors and grading the corrections are shared work and are left out. `ldpc`
is a compiled C++ extension; this is Python, NumPy and `gf2`. **That
comparison is context, not a result** — the result is the agreement in the
table above.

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
