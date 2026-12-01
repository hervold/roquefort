"""Tests for the bit tree wrappers.

Mirrors the Rust tests in ``rust-bio/src/data_structures/bit_tree.rs``.
"""

import pytest

from roquefort import MaxBitTree, SumBitTree


class TestBitTree:
    def test_bit_tree(self):
        bit = MaxBitTree(10)

        bit.set(0, (1, 0))
        bit.set(1, (1, 1))
        bit.set(2, (2, 2))
        bit.set(3, (3, 3))
        bit.set(4, (2, 4))
        bit.set(5, (2, 5))
        bit.set(6, (4, 6))
        bit.set(7, (5, 7))

        assert bit.get(0) == (1, 0)
        assert bit.get(1) == (1, 1)
        assert bit.get(2) == (2, 2)
        assert bit.get(3) == (3, 3)
        assert bit.get(4) == (3, 3)
        assert bit.get(5) == (3, 3)
        assert bit.get(6) == (4, 6)
        assert bit.get(7) == (5, 7)

    def test_max_bit_tree_get_out_of_range(self):
        bit = MaxBitTree(3)
        with pytest.raises(ValueError):
            bit.get(3)

    def test_max_bit_tree_set_out_of_range(self):
        bit = MaxBitTree(3)
        with pytest.raises(ValueError):
            bit.set(3, (1, 1))

    def test_max_bit_tree_len(self):
        bit = MaxBitTree(5)
        assert len(bit) == 5
        assert bit.len() == 5

    def test_sum_bit_tree(self):
        bit = SumBitTree(10)
        bit.set(0, 1)
        bit.set(1, 2)
        bit.set(2, 3)
        bit.set(3, 4)
        bit.set(4, 5)
        assert bit.get(0) == 1
        assert bit.get(1) == 3
        assert bit.get(2) == 6
        assert bit.get(3) == 10
        assert bit.get(4) == 15

    def test_sum_bit_tree_get_out_of_range(self):
        bit = SumBitTree(3)
        with pytest.raises(ValueError):
            bit.get(3)

    def test_sum_bit_tree_set_out_of_range(self):
        bit = SumBitTree(3)
        with pytest.raises(ValueError):
            bit.set(3, 1)
