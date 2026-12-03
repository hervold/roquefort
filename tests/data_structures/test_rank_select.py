"""Tests for the RankSelect wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/rank_select.rs``.
"""

import pytest

from roquefort import RankSelect


def make_bits(n, ones):
    bits = [False] * n
    for i in ones:
        bits[i] = True
    return bits


class TestRankSelect:
    def test_select_start(self):
        bits = make_bits(900, [64])
        rs = RankSelect(bits, 1)
        assert rs.select_1(1) == 64

    def test_select_end(self):
        bits = make_bits(900, [50])
        rs = RankSelect(bits, 1)
        assert rs.select_1(1) == 50

    def test_rank_select(self):
        bits = make_bits(64, [5, 32])
        rs = RankSelect(bits, 1)
        assert rs.rank_1(1) == 0
        assert rs.rank_1(5) == 1
        assert rs.rank_1(6) == 1
        assert rs.rank_1(7) == 1
        assert rs.rank_1(32) == 2
        assert rs.rank_1(33) == 2
        assert rs.rank_1(64) is None
        assert rs.select_1(0) is None
        assert rs.select_1(1) == 5
        assert rs.select_1(2) == 32
        assert rs.rank_0(1) == 2
        assert rs.rank_0(4) == 5
        assert rs.rank_0(5) == 5
        assert rs.select_0(0) is None
        assert rs.select_0(1) == 0
        assert rs.get(5) is True
        assert rs.get(1) is False
        assert rs.get(32) is True

    def test_rank_select2(self):
        bits = make_bits(64, [5, 32])
        rs = RankSelect(bits, 1)
        assert rs.select_1(2) == 32

    def test_select(self):
        rs = RankSelect([True, False], 1)
        assert rs.select_0(0) is None
        assert rs.select_1(0) is None
        assert rs.select_0(1) == 1
        assert rs.select_1(1) == 0
        assert rs.select_0(2) is None
        assert rs.select_1(2) is None

    def test_single_select(self):
        rs = RankSelect([True], 1)
        assert rs.select_1(0) is None
        assert rs.select_1(1) == 0
        assert rs.select_0(0) is None
        assert rs.select_0(1) is None

        rs = RankSelect([False], 1)
        assert rs.select_1(1) is None
        assert rs.select_1(0) is None
        assert rs.select_0(0) is None
        assert rs.select_0(1) == 0
        assert rs.rank_0(0) == 1
        assert rs.rank_1(0) == 0

    def test_select_against_naive_sparse(self):
        one_positions = [3, 70, 71, 72, 500, 900, 901, 1023]
        bits = make_bits(1024, one_positions)
        zero_positions = [i for i in range(1024) if i not in one_positions]

        for k in [1, 2, 4, 8]:
            rs = RankSelect(bits, k)
            for i, expected in enumerate(one_positions):
                assert rs.select_1(i + 1) == expected, f"k={k}"
            assert rs.select_1(len(one_positions) + 1) is None
            for i, expected in enumerate(zero_positions):
                assert rs.select_0(i + 1) == expected, f"k={k}"
            assert rs.select_0(len(zero_positions) + 1) is None

    def test_rank_k(self):
        bits = make_bits(72, [63])
        rs = RankSelect(bits, 2)
        assert rs.rank_1(63) == 1
        assert rs.rank_1(64) == 1
        assert rs.rank_1(71) == 1

    def test_push_basic_rank_select(self):
        rs = RankSelect([], 1)
        for b in [True, False, True, True, False]:
            rs.push(b)
        assert rs.rank_1(0) == 1
        assert rs.rank_1(4) == 3
        assert rs.rank_0(4) == 2
        assert rs.select_1(1) == 0
        assert rs.select_1(3) == 3
        assert rs.select_0(2) == 4

    def test_push_equivalent_to_new(self):
        # Deterministic xorshift, mirroring the Rust test.
        state = 0x9E3779B97F4A7C15

        def next_bit():
            nonlocal state
            state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
            state ^= (state >> 7) & 0xFFFFFFFFFFFFFFFF
            state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
            return state & 1 == 1

        for k in [1, 2, 4]:
            for n in [0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 200, 257]:
                bits = []
                pushed = RankSelect([], k)
                for _ in range(n):
                    b = next_bit()
                    bits.append(b)
                    pushed.push(b)
                built = RankSelect(bits, k)
                assert pushed.len() == built.len()
                for i in range(built.len()):
                    assert pushed.get(i) == built.get(i)
                    assert pushed.rank_1(i) == built.rank_1(i)
                    assert pushed.rank_0(i) == built.rank_0(i)
                for j in range(1, 8):
                    assert pushed.select_1(j) == built.select_1(j)
                    assert pushed.select_0(j) == built.select_0(j)

    def test_extend_basic(self):
        rs = RankSelect([], 1)
        rs.extend([True, False, True, True, False])
        assert rs.rank_1(4) == 3
        assert rs.rank_0(4) == 2
        assert rs.select_1(3) == 3
        assert rs.select_0(2) == 4

    def test_extend_equivalent_to_push_and_new(self):
        state = 0x2545F4914F6CDD1D

        def next_bit():
            nonlocal state
            state ^= (state << 13) & 0xFFFFFFFFFFFFFFFF
            state ^= (state >> 7) & 0xFFFFFFFFFFFFFFFF
            state ^= (state << 17) & 0xFFFFFFFFFFFFFFFF
            return state & 1 == 1

        for k in [1, 2, 4]:
            for split in [0, 1, 8, 31, 32, 33, 64, 100]:
                for tail in [0, 1, 7, 32, 65]:
                    prefix = [next_bit() for _ in range(split)]
                    extra = [next_bit() for _ in range(tail)]

                    # (a) extend vs push-one-by-one, from the same prefix.
                    by_extend = RankSelect([], k)
                    by_extend.extend(prefix)
                    by_push = RankSelect([], k)
                    by_push.extend(prefix)
                    for b in extra:
                        by_push.push(b)
                    by_extend.extend(extra)
                    for i in range(by_extend.len()):
                        assert by_extend.get(i) == by_push.get(i)
                        assert by_extend.rank_1(i) == by_push.rank_1(i)

                    # (b) extended structure vs the concatenation built with new.
                    built = RankSelect(prefix + extra, k)
                    for i in range(built.len()):
                        assert by_extend.get(i) == built.get(i)
                        assert by_extend.rank_1(i) == built.rank_1(i)

    def test_rank_alias(self):
        bits = make_bits(64, [5, 32])
        rs = RankSelect(bits, 1)
        assert rs.rank(5) == rs.rank_1(5)
        assert rs.select(2) == rs.select_1(2)

    def test_k_zero(self):
        with pytest.raises(ValueError):
            RankSelect([True, False], 0)

    def test_get_out_of_range(self):
        rs = RankSelect([True], 1)
        with pytest.raises(ValueError):
            rs.get(1)

    def test_len_and_k(self):
        bits = make_bits(64, [5, 32])
        rs = RankSelect(bits, 3)
        assert len(rs) == 64
        assert rs.len() == 64
        assert rs.k() == 3
