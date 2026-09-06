"""
Decoders for quantum LDPC codes: belief propagation and OSD post-processing.

BP alone converges poorly on quantum codes, because the unavoidable four-cycles
in a CSS Tanner graph and the degenerate errors (distinct errors with identical
syndromes) break the assumptions BP is built on. The standard remedy is to
follow BP with ordered statistics decoding, which turns the soft output into an
exact GF(2) solve on the most-likely-error support. That solve is rank
computation and linear solution over GF(2) -- delegated to the `gf2` package.
"""

from __future__ import annotations

from dataclasses import dataclass

import gf2
import numpy as np


@dataclass
class DecodeResult:
    """Outcome of a single decode.

    Attributes:
        correction: Proposed error pattern, length n.
        converged: Whether BP reached a syndrome-consistent hard decision.
        iterations: BP iterations actually used.
        used_osd: Whether OSD post-processing was invoked.
    """

    correction: np.ndarray
    converged: bool
    iterations: int
    used_osd: bool = False


class BeliefPropagationDecoder:
    """Syndrome-based min-sum belief propagation on a binary Tanner graph.

    Args:
        h: (m, n) parity check matrix.
        error_rate: Prior probability that any given qubit carries an error.
        max_iter: Maximum message-passing rounds.
        ms_scale: Min-sum normalisation factor. 1.0 is plain min-sum, which
            overestimates message magnitudes; scaling by ~0.625-0.8 is the
            usual correction and is what makes min-sum competitive with the
            more expensive sum-product rule.
    """

    def __init__(self, h: np.ndarray, error_rate: float = 0.05, max_iter: int = 32,
                 ms_scale: float = 0.625):
        self.h = np.asarray(h, dtype=np.uint8)
        self.m, self.n = self.h.shape
        self.error_rate = error_rate
        self.max_iter = max_iter
        self.ms_scale = ms_scale

        # Adjacency, precomputed once: message passing only touches these.
        self.check_neighbors = [np.flatnonzero(self.h[i]) for i in range(self.m)]
        self.bit_neighbors = [np.flatnonzero(self.h[:, j]) for j in range(self.n)]

        p = min(max(error_rate, 1e-9), 1 - 1e-9)
        self.prior_llr = np.log((1 - p) / p)

    def decode(self, syndrome: np.ndarray) -> DecodeResult:
        """Run BP against a syndrome and return the hard decision."""
        syndrome = np.asarray(syndrome, dtype=np.uint8)
        # messages[i][t] is the message from check i to its t-th neighbour
        messages = [np.zeros(len(nb)) for nb in self.check_neighbors]
        llr = np.full(self.n, self.prior_llr, dtype=float)

        for iteration in range(1, self.max_iter + 1):
            # --- check nodes -> bits (min-sum) ---
            for i, nb in enumerate(self.check_neighbors):
                if nb.size == 0:
                    continue
                incoming = llr[nb] - messages[i]
                signs = np.where(incoming >= 0, 1.0, -1.0)
                mags = np.abs(incoming)
                total_sign = np.prod(signs) * (1.0 if syndrome[i] == 0 else -1.0)

                # For each edge: product of other signs, min of other magnitudes.
                if nb.size == 1:
                    outgoing = np.array([total_sign * self.prior_llr])
                else:
                    order = np.argsort(mags)
                    smallest, second = mags[order[0]], mags[order[1]]
                    other_min = np.where(np.arange(nb.size) == order[0], second, smallest)
                    outgoing = total_sign * signs * other_min * self.ms_scale
                messages[i] = outgoing

            # --- bits: prior plus everything coming in ---
            llr = np.full(self.n, self.prior_llr, dtype=float)
            for i, nb in enumerate(self.check_neighbors):
                np.add.at(llr, nb, messages[i])

            hard = (llr < 0).astype(np.uint8)
            if np.array_equal((self.h @ hard) & 1, syndrome):
                return DecodeResult(hard, True, iteration)

        return DecodeResult((llr < 0).astype(np.uint8), False, self.max_iter)

    def soft_output(self, syndrome: np.ndarray) -> tuple[np.ndarray, DecodeResult]:
        """Decode and also return the final per-qubit LLRs."""
        result = self.decode(syndrome)
        llr = np.full(self.n, self.prior_llr, dtype=float)
        # Recompute the posterior for the returned decision so callers can rank
        # qubits by reliability without re-running the whole schedule.
        messages = [np.zeros(len(nb)) for nb in self.check_neighbors]
        syndrome = np.asarray(syndrome, dtype=np.uint8)
        for _ in range(min(result.iterations, self.max_iter)):
            for i, nb in enumerate(self.check_neighbors):
                if nb.size == 0:
                    continue
                incoming = llr[nb] - messages[i]
                signs = np.where(incoming >= 0, 1.0, -1.0)
                mags = np.abs(incoming)
                total_sign = np.prod(signs) * (1.0 if syndrome[i] == 0 else -1.0)
                if nb.size == 1:
                    messages[i] = np.array([total_sign * self.prior_llr])
                else:
                    order = np.argsort(mags)
                    other_min = np.where(
                        np.arange(nb.size) == order[0], mags[order[1]], mags[order[0]]
                    )
                    messages[i] = total_sign * signs * other_min * self.ms_scale
            llr = np.full(self.n, self.prior_llr, dtype=float)
            for i, nb in enumerate(self.check_neighbors):
                np.add.at(llr, nb, messages[i])
        return llr, result


class OSDDecoder:
    """Order-0 ordered statistics decoding.

    Given a ranking of qubits by how likely they are to carry an error, take
    the most-likely ones whose columns of H are linearly independent until the
    rank of H is reached, then solve exactly on that support and set every
    other qubit to zero. The result always reproduces the syndrome, which is
    what BP on its own cannot promise.

    Args:
        h: (m, n) parity check matrix.
    """

    def __init__(self, h: np.ndarray):
        self.h = np.asarray(h, dtype=np.uint8)
        self.m, self.n = self.h.shape
        # Columns as packed integers, so independence testing is an XOR chain.
        self.columns = [
            int("".join(str(b) for b in reversed(self.h[:, j].tolist())), 2)
            for j in range(self.n)
        ]
        self.rank = gf2.rank(gf2.SparseGF2Matrix(self.m, self.n, self.h.tolist()))

    def decode(self, syndrome: np.ndarray, order: np.ndarray) -> np.ndarray:
        """Solve on the most-likely-error information set.

        Args:
            syndrome: Length-m target syndrome.
            order: Qubit indices, most likely to be in error first.

        Returns:
            A length-n correction reproducing ``syndrome``.
        """
        syndrome = np.asarray(syndrome, dtype=np.uint8)

        # Greedily grow an independent set of columns, most-likely first.
        basis: list[int] = []
        support: list[int] = []
        for j in order:
            reduced = self.columns[j]
            for pivot in basis:
                reduced = min(reduced, reduced ^ pivot)
            if reduced:
                basis.append(reduced)
                basis.sort(reverse=True)
                support.append(int(j))
                if len(support) == self.rank:
                    break

        if not support:
            return np.zeros(self.n, dtype=np.uint8)

        # Exact GF(2) solve restricted to that support.
        sub = self.h[:, support]
        solution = gf2.solve(
            gf2.SparseGF2Matrix(self.m, len(support), sub.tolist()),
            [int(b) for b in syndrome],
        )
        correction = np.zeros(self.n, dtype=np.uint8)
        if solution is not None:
            correction[support] = np.array(solution, dtype=np.uint8)
        return correction


class BPOSDDecoder:
    """Belief propagation, falling back to OSD when BP does not converge.

    This is the standard quantum LDPC decoder: BP handles the easy syndromes
    quickly, and OSD guarantees a syndrome-consistent answer for the rest.
    """

    def __init__(self, h: np.ndarray, error_rate: float = 0.05, max_iter: int = 32,
                 ms_scale: float = 0.625):
        self.bp = BeliefPropagationDecoder(h, error_rate, max_iter, ms_scale)
        self.osd = OSDDecoder(h)
        self.h = self.bp.h

    def decode(self, syndrome: np.ndarray) -> DecodeResult:
        llr, result = self.bp.soft_output(syndrome)
        if result.converged:
            return result

        # Least reliable (smallest LLR) first: those are the likeliest errors.
        order = np.argsort(llr)
        correction = self.osd.decode(syndrome, order)
        consistent = np.array_equal((self.h @ correction) & 1, np.asarray(syndrome, dtype=np.uint8))
        return DecodeResult(correction, consistent, result.iterations, used_osd=True)
