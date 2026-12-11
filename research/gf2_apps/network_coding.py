"""
Network Coding Applications using Optimized GF(2) Operations
===========================================================

This demonstrates how the bitwise GF(2) optimizations can be applied to:
1. Random Linear Network Coding (RLNC)
2. Packet recovery in lossy networks
3. XOR-based erasure codes
4. Network error correction

Applications:
- Peer-to-peer file sharing (BitTorrent-like)
- Content delivery networks (CDN)
- Wireless sensor networks
- Satellite communications
- 5G network slicing
"""

import math
import numpy as np
import random
import time
from gf2_solver import (pack_vector, unpack_vector, gaussian_elimination_GF2_bitwise,
                        get_secret_integer_bitwise, get_secret_integer_generic)


class NetworkCoder:
    """
    Network coding implementation using optimized GF(2) operations.
    Used for efficient data transmission over lossy networks.
    """

    def __init__(self, num_packets, packet_size):
        """
        Initialize network coder.
        
        Args:
            num_packets: Number of original packets (k)
            packet_size: Size of each packet in bits
        """
        self.k = num_packets
        self.packet_size = packet_size
        self.encoding_matrix = None

    def generate_random_encoding_matrix(self, num_coded_packets):
        """
        Generate random linear encoding matrix over GF(2).
        Each coded packet is a linear combination of original packets.
        """
        self.n = num_coded_packets
        self.encoding_matrix = []

        for i in range(self.n):
            # Generate random coefficient vector
            coeffs = [random.randint(0, 1) for _ in range(self.k)]
            # Ensure at least one coefficient is 1
            if sum(coeffs) == 0:
                coeffs[random.randint(0, self.k - 1)] = 1
            self.encoding_matrix.append(coeffs)

        return self.encoding_matrix

    def encode_packets_bitwise(self, original_packets):
        """
        Encode original packets using random linear network coding.
        Uses bitwise XOR operations for efficiency.
        """
        if len(original_packets) != self.k:
            raise ValueError(f"Expected {self.k} packets, got {len(original_packets)}")

        start_time = time.time()
        coded_packets = []

        for i in range(self.n):
            # Initialize coded packet as zeros
            coded_packet = [0] * self.packet_size

            # XOR original packets according to encoding coefficients
            for j in range(self.k):
                if self.encoding_matrix[i][j] == 1:
                    for bit_idx in range(self.packet_size):
                        coded_packet[bit_idx] ^= original_packets[j][bit_idx]

            coded_packets.append(coded_packet)

        elapsed = time.time() - start_time
        return coded_packets, elapsed

    def decode_packets_bitwise(self, received_packets, received_coefficients):
        """
        Decode original packets from received coded packets using GF(2) solver.
        This is where your optimized Gaussian elimination really shines!
        """
        if len(received_packets) < self.k:
            raise ValueError(f"Need at least {self.k} packets to decode, got {len(received_packets)}")

        start_time = time.time()

        # Take first k linearly independent packets
        selected_packets = []
        selected_coeffs = []

        for i, (packet, coeffs) in enumerate(zip(received_packets, received_coefficients)):
            test_coeffs = selected_coeffs + [coeffs]

            # Check if linearly independent using our helper
            if self._is_independent_set(test_coeffs):
                selected_packets.append(packet)
                selected_coeffs.append(coeffs)

                if len(selected_packets) == self.k:
                    break

        if len(selected_packets) < self.k:
            raise ValueError("Insufficient linearly independent packets")

        # Solve the system: coeffs * original = received
        # We need to invert the coefficient matrix
        coeff_matrix = selected_coeffs

        # Use our optimized GF(2) Gaussian elimination
        original_packets = []

        # Solve for each bit position independently
        for bit_pos in range(self.packet_size):
            # Extract bit values at this position from all received packets
            bit_vector = [packet[bit_pos] for packet in selected_packets]

            # Solve: coeff_matrix * original_bits = bit_vector
            solution_bits = self._solve_gf2_system_bitwise(coeff_matrix, bit_vector)

            # Store this bit position for all original packets
            if bit_pos == 0:
                original_packets = [[0] * self.packet_size for _ in range(self.k)]

            for j in range(self.k):
                original_packets[j][bit_pos] = solution_bits[j]

        elapsed = time.time() - start_time
        return original_packets, elapsed

    @staticmethod
    def _gf2_rank(vectors):
        """Rank of a set of binary vectors over GF(2)."""
        packed = [
            int("".join(str(int(b)) for b in reversed(list(v))), 2) for v in vectors
        ]
        n_cols = len(list(vectors[0]))
        rank, bit = 0, 1
        for _ in range(n_cols):
            pivot = next((i for i in range(rank, len(packed)) if packed[i] & bit), None)
            if pivot is not None:
                packed[rank], packed[pivot] = packed[pivot], packed[rank]
                for i in range(rank + 1, len(packed)):
                    if packed[i] & bit:
                        packed[i] ^= packed[rank]
                rank += 1
            bit <<= 1
        return rank

    def _is_independent_set(self, vectors):
        """Check if vectors are linearly independent over GF(2).

        This must be GF(2) rank, not real rank. np.linalg.matrix_rank on a
        float copy answers a different question and disagrees on roughly 9% of
        random binary matrices: [[1,1,0],[0,1,1],[1,0,1]] has real rank 3 but
        GF(2) rank 2, because the three rows XOR to zero. Since GF(2)
        independence is exactly the decodability condition for linear network
        coding, the real-rank version reported undecodable sets as decodable.
        """
        if not vectors:
            return True

        return self._gf2_rank(vectors) == len(vectors)

    def _solve_gf2_system_bitwise(self, matrix, vector):
        """
        Solve Ax = b over GF(2) using optimized operations.
        """
        n = len(matrix)

        # Augment matrix with vector
        augmented = []
        for i in range(n):
            augmented.append(matrix[i] + [vector[i]])

        # Use bitwise Gaussian elimination
        packed_rows = [pack_vector(row) for row in augmented]
        echelon_rows, pivot_cols = gaussian_elimination_GF2_bitwise(packed_rows, n + 1)

        # Back substitution
        solution = [0] * n
        for i in reversed(range(len(pivot_cols))):
            col = pivot_cols[i]
            if col < n:  # Not the augmented column
                # Extract equation: solution[col] + sum = rhs
                rhs = (echelon_rows[i] >> n) & 1  # Augmented part
                sum_val = 0
                for j in range(col + 1, n):
                    if (echelon_rows[i] >> j) & 1:
                        sum_val ^= solution[j]
                solution[col] = sum_val ^ rhs

        return solution


class ErasureDecoder:
    """
    Erasure code decoder for packet loss recovery.
    Used in distributed storage and streaming applications.
    """

    def __init__(self, k, n):
        """
        Initialize (n, k) erasure code.
        k = number of data packets
        n = total number of packets (including redundancy)
        """
        self.k = k
        self.n = n
        self.redundancy = n - k

    def generate_generator_matrix(self, attempts=25):
        """Generate a systematic generator matrix [I | P] over GF(2).

        :param attempts: How many random parity matrices to try before
            returning the best one found.
        :return: The k x n generator matrix.

        Note:
            No binary code with these parameters is MDS. Reed-Solomon-style
            "any k of n packets suffice" needs an extension field GF(2^m);
            over GF(2) some erasure patterns are simply unrecoverable no
            matter how the parity is chosen. What this does is reject the
            degenerate draws -- an all-zero parity column, or two identical
            columns, neither of which adds any recovery capability -- and keep
            the draw that recovers the most erasure patterns. Use
            :meth:`erasure_recovery_rate` to see what a given matrix achieves.
        """
        best, best_score = None, -1

        for _ in range(attempts):
            generator = []
            for i in range(self.k):
                row = [0] * self.n
                row[i] = 1
                generator.append(row)
            for i in range(self.k):
                for j in range(self.k, self.n):
                    generator[i][j] = random.randint(0, 1)

            columns = [tuple(generator[i][j] for i in range(self.k)) for j in range(self.k, self.n)]
            if any(not any(c) for c in columns):
                continue  # an all-zero parity column carries no information
            if len(set(columns)) != len(columns):
                continue  # duplicate parity columns are redundant with each other

            self.generator_matrix = generator
            score = self.erasure_recovery_rate(samples=200)
            if score > best_score:
                best, best_score = [r[:] for r in generator], score
            if best_score == 1.0:
                break

        if best is None:  # every draw was degenerate; fall back to the last one
            best = generator

        self.generator_matrix = best
        return best

    def erasure_recovery_rate(self, max_losses=None, samples=None):
        """Fraction of erasure patterns this generator matrix can recover.

        :param max_losses: Largest number of simultaneous losses to consider;
            defaults to the number of parity packets.
        :param samples: If given, estimate from this many random patterns
            instead of enumerating them. The number of patterns grows as
            C(n, r), so exhaustive scoring is only affordable for small codes.
            The patterns are drawn uniformly from the same set the exhaustive
            count enumerates, so both modes estimate the same quantity.
        :return: Fraction in [0, 1].
        """
        import itertools

        max_losses = self.n - self.k if max_losses is None else max_losses

        if samples is not None:
            # A loss count r covers C(n, r) patterns, so it must be drawn with
            # that weight. Drawing r uniformly over-samples the few patterns
            # with little loss, which are the easiest to recover, and inflated
            # the estimate well above the exhaustive rate.
            counts = range(max_losses + 1)
            weights = [math.comb(self.n, r) for r in counts]
            patterns = [
                tuple(random.sample(range(self.n), r))
                for r in random.choices(counts, weights=weights, k=samples)
            ]
        else:
            patterns = [
                losses
                for r in range(max_losses + 1)
                for losses in itertools.combinations(range(self.n), r)
            ]

        recoverable = total = 0
        for losses in patterns:
            total += 1
            kept = [i for i in range(self.n) if i not in losses]
            basis = []
            rank = 0
            for pos in kept:
                if pos < self.k:
                    row = [0] * self.k
                    row[pos] = 1
                else:
                    row = [self.generator_matrix[j][pos] for j in range(self.k)]
                packed = int("".join(str(b) for b in reversed(row)), 2)
                for pivot in basis:
                    packed = min(packed, packed ^ pivot)
                if packed:
                    basis.append(packed)
                    basis.sort(reverse=True)
                    rank += 1
                    if rank == self.k:
                        break
            recoverable += rank == self.k

        return recoverable / total if total else 1.0

    def encode_systematic_bitwise(self, data_packets):
        """Encode data packets into codeword."""
        if len(data_packets) != self.k:
            raise ValueError(f"Expected {self.k} data packets")

        start_time = time.time()

        packet_size = len(data_packets[0])
        codeword = data_packets[:]  # Systematic part

        # Generate parity packets
        for i in range(self.redundancy):
            parity_packet = [0] * packet_size

            for j in range(self.k):
                if self.generator_matrix[j][self.k + i] == 1:
                    for bit_idx in range(packet_size):
                        parity_packet[bit_idx] ^= data_packets[j][bit_idx]

            codeword.append(parity_packet)

        elapsed = time.time() - start_time
        return codeword, elapsed

    def decode_erasures_bitwise(self, received_packets, erasure_positions):
        """
        Decode original data from received packets with erasures.

        :param received_packets: Every surviving packet, in position order:
            one for each position not listed in ``erasure_positions``.
        :param erasure_positions: Positions of the lost packets.
        """
        if len(received_packets) < self.k:
            raise ValueError(f"Need at least {self.k} packets to decode")

        start_time = time.time()

        # Extract generator submatrix for received positions.
        received_positions = [i for i in range(self.n) if i not in erasure_positions]
        if len(received_packets) != len(received_positions):
            raise ValueError(
                f"expected one packet per surviving position ({len(received_positions)}), "
                f"got {len(received_packets)}"
            )

        def generator_row(pos):
            """The coefficient row describing how packet `pos` was built."""
            if pos < self.k:  # systematic packet: it *is* data packet `pos`
                row = [0] * self.k
                row[pos] = 1
                return row
            return [self.generator_matrix[j][pos] for j in range(self.k)]

        # Greedily pick k received packets whose rows are independent over
        # GF(2), rather than blindly taking the first k. Any k survivors need
        # not span the message space -- losing a data packet whose only parity
        # coverage sits outside the first k made an otherwise recoverable
        # erasure pattern look unrecoverable.
        submatrix, selected_positions, basis = [], [], []
        for pos in received_positions:
            row = generator_row(pos)
            packed = int("".join(str(b) for b in reversed(row)), 2)
            reduced = packed
            for pivot in basis:
                reduced = min(reduced, reduced ^ pivot)
            if reduced:
                basis.append(reduced)
                basis.sort(reverse=True)
                submatrix.append(row)
                selected_positions.append(pos)
                if len(submatrix) == self.k:
                    break

        if len(submatrix) < self.k:
            raise ValueError(
                "surviving packets do not span the message space; "
                f"rank {len(submatrix)} of {self.k} required"
            )

        # Decode using bitwise solver
        packet_size = len(received_packets[0])
        decoded_data = []

        for bit_pos in range(packet_size):
            # received_packets is aligned with received_positions, so map the
            # chosen positions back to their packets.
            index_of = {pos: i for i, pos in enumerate(received_positions)}
            bit_vector = [received_packets[index_of[pos]][bit_pos] for pos in selected_positions]
            solution_bits = self._solve_systematic_gf2(submatrix, bit_vector, selected_positions)

            if bit_pos == 0:
                decoded_data = [[0] * packet_size for _ in range(self.k)]

            for j in range(self.k):
                decoded_data[j][bit_pos] = solution_bits[j]

        elapsed = time.time() - start_time
        return decoded_data, elapsed

    def _solve_systematic_gf2(self, matrix, vector, positions=None):
        """Solve ``matrix @ x = vector`` over GF(2) by Gaussian elimination.

        :param matrix: k x k binary coefficient matrix.
        :param vector: Right-hand side of length k.
        :param positions: Unused; kept so existing callers keep working.
        :return: The solution vector, length k.
        :raises ValueError: If the system is singular over GF(2), which means
            the surviving packets do not determine the original data.

        This used to copy surviving systematic packets straight through and
        leave every erased one at zero -- the comment called it a "simplified
        implementation". The effect was that erasures confined to parity
        packets appeared to decode, while losing any *data* packet silently
        returned zeros for it. That is precisely the case erasure coding
        exists to handle, and the demo reported it as a recovery failure with
        no indication of why.
        """
        n = self.k
        # Pack each row plus its RHS bit into one integer: bit n is the RHS.
        rows = [
            int("".join(str(b) for b in reversed(matrix[i])), 2) | (int(vector[i]) & 1) << n
            for i in range(n)
        ]

        pivot_of_col = {}
        row_index = 0
        for col in range(n):
            bit = 1 << col
            pivot = next((i for i in range(row_index, n) if rows[i] & bit), None)
            if pivot is None:
                continue
            rows[row_index], rows[pivot] = rows[pivot], rows[row_index]
            for i in range(n):
                if i != row_index and rows[i] & bit:
                    rows[i] ^= rows[row_index]
            pivot_of_col[col] = row_index
            row_index += 1

        if len(pivot_of_col) < n:
            raise ValueError(
                "surviving packets do not span the message space; "
                f"rank {len(pivot_of_col)} of {n} required"
            )

        return [(rows[pivot_of_col[col]] >> n) & 1 for col in range(n)]


def benchmark_network_coding():
    """Benchmark network coding applications."""
    print("=== Network Coding Benchmark ===")

    # Test different parameters
    test_cases = [
        (4, 6, 32),  # k=4, n=6, 32-bit packets
        (8, 12, 64),  # k=8, n=12, 64-bit packets
        (16, 24, 128),  # k=16, n=24, 128-bit packets
    ]

    for k, n, packet_size in test_cases:
        print(f"\nTesting RLNC with k={k}, n={n}, packet_size={packet_size}:")

        # Create network coder
        coder = NetworkCoder(k, packet_size)
        coder.generate_random_encoding_matrix(n)

        # Generate test data
        original_packets = []
        for i in range(k):
            packet = [random.randint(0, 1) for _ in range(packet_size)]
            original_packets.append(packet)

        # Encode
        coded_packets, encode_time = coder.encode_packets_bitwise(original_packets)
        print(f"  Encoding time: {encode_time*1000:.3f} ms")

        # A receiver collects coded packets until k of them are linearly
        # independent, so it must be handed more than k. Exactly k random
        # GF(2) vectors are all-independent only about 29% of the time
        # (prod(1 - 2**-i)), which is why passing coded_packets[:k] made this
        # benchmark report a decoding failure on most runs.
        received_packets = coded_packets
        received_coeffs = coder.encoding_matrix

        # Decode
        try:
            decoded_packets, decode_time = coder.decode_packets_bitwise(received_packets, received_coeffs)
            print(f"  Decoding time: {decode_time*1000:.3f} ms")

            # Verify correctness
            correct = all(original_packets[i] == decoded_packets[i] for i in range(k))
            print(f"  Decoding correct: {correct}")

        except Exception as e:
            print(f"  Decoding failed: {e}")


def demo_content_distribution():
    """Demonstrate content distribution scenario."""
    print("\n=== Content Distribution Demo ===")

    # Scenario: Distributing a file over a lossy network
    file_size = 1024  # bits
    packet_size = 128  # bits per packet
    k = file_size // packet_size  # 8 packets
    n = k + 4  # Add 4 redundant packets

    print(f"Distributing {file_size}-bit file in {k} packets of {packet_size} bits each")
    print(f"Adding {n-k} redundant packets for fault tolerance")

    # Create erasure coder
    erasure_coder = ErasureDecoder(k, n)
    erasure_coder.generate_generator_matrix()

    # Generate file data
    file_data = []
    for i in range(k):
        packet = [random.randint(0, 1) for _ in range(packet_size)]
        file_data.append(packet)

    # Encode with redundancy
    encoded_packets, encode_time = erasure_coder.encode_systematic_bitwise(file_data)
    print(f"Encoding completed in {encode_time*1000:.3f} ms")

    # Simulate network losses (lose up to 4 packets)
    num_losses = 3
    loss_positions = random.sample(range(n), num_losses)

    received_packets = [encoded_packets[i] for i in range(n) if i not in loss_positions]
    print(f"Lost {num_losses} packets at positions {loss_positions}")
    print(f"Received {len(received_packets)} out of {n} packets")

    # Decode. The decoder needs every survivor: it picks k independent ones
    # itself, and the first k need not be independent.
    try:
        decoded_data, decode_time = erasure_coder.decode_erasures_bitwise(received_packets,
                                                                          loss_positions)
        print(f"Decoding completed in {decode_time*1000:.3f} ms")

        # Verify
        success = all(file_data[i] == decoded_data[i] for i in range(k))
        print(f"File recovery successful: {success}")

    except ValueError as e:  # an unrecoverable loss pattern; anything else is a bug
        print(f"Decoding failed: {e}")


if __name__ == "__main__":
    # Run benchmarks
    benchmark_network_coding()

    # Run content distribution demo
    demo_content_distribution()
