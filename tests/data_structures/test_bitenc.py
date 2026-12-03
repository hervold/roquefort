"""Tests for the BitEnc wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/bitenc.rs``.
"""

import pytest

from roquefort import BitEnc


class TestBitEnc:
    def test_bitenc(self):
        bitenc = BitEnc(2)
        bitenc.push(0)
        bitenc.push(2)
        bitenc.push(1)
        values = bitenc.iter()
        assert values == [0, 2, 1]
        bitenc.set(1, 3)
        values = bitenc.iter()
        assert values == [0, 3, 1]

    def test_push_values(self):
        bitenc = BitEnc(2)
        bitenc.push_values(32, 0)
        assert bitenc.nr_blocks() == 2
        assert bitenc.nr_symbols() == 32
        assert bitenc.iter() == [0] * 32

    def test_push_values_edge_cases(self):
        bitenc = BitEnc(7)

        bitenc.push_values(5, 0b101010)
        values = bitenc.iter()
        assert values == [42, 42, 42, 42, 42]
        assert bitenc.nr_blocks() == 2
        assert bitenc.nr_symbols() == 5

        bitenc.push_values(1, 23)
        values = bitenc.iter()
        assert values == [42, 42, 42, 42, 42, 23]
        assert bitenc.nr_blocks() == 2
        assert bitenc.nr_symbols() == 6

        bitenc.push_values(12, 17)
        values = bitenc.iter()
        assert values == [
            42, 42, 42, 42, 42, 23, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 17,
        ]
        assert bitenc.nr_blocks() == 5
        assert bitenc.nr_symbols() == 18

    def test_issue29(self):
        for w in range(2, 9):
            vec = BitEnc.with_capacity(w, 1000)
            for i in range(1000):
                vec.push(1)
            assert vec.nr_symbols() == 1000
            assert vec.iter() == [1] * 1000

    def test_with_capacity(self):
        bitenc = BitEnc.with_capacity(3, 42)
        assert bitenc.nr_symbols() == 0
        assert bitenc.is_empty() is True

    def test_width_validation(self):
        with pytest.raises(ValueError):
            BitEnc(0)
        with pytest.raises(ValueError):
            BitEnc(9)
        with pytest.raises(ValueError):
            BitEnc.with_capacity(0, 10)

    def test_value_out_of_range(self):
        bitenc = BitEnc(2)
        with pytest.raises(ValueError):
            bitenc.push(4)
        with pytest.raises(ValueError):
            bitenc.push_values(1, 4)
        bitenc.push(3)
        with pytest.raises(ValueError):
            bitenc.set(0, 4)

    def test_get(self):
        bitenc = BitEnc(4)
        for value in [1, 2, 3, 4]:
            bitenc.push(value)
        assert bitenc.get(0) == 1
        assert bitenc.get(1) == 2
        assert bitenc.get(2) == 3
        assert bitenc.get(3) == 4
        assert bitenc.get(4) is None

    def test_set_out_of_range(self):
        bitenc = BitEnc(4)
        with pytest.raises(ValueError):
            bitenc.set(0, 1)

    def test_clear(self):
        bitenc = BitEnc(4)
        bitenc.push(1)
        bitenc.push(2)
        bitenc.clear()
        assert bitenc.is_empty() is True
        assert len(bitenc) == 0
        assert bitenc.get(0) is None

    def test_len_and_eq(self):
        bitenc = BitEnc(2)
        bitenc.push(0)
        bitenc.push(2)
        bitenc.push(1)
        assert len(bitenc) == 3
        assert bitenc.nr_symbols() == 3
        assert bitenc.width() == 2

        other = BitEnc(2)
        other.push(0)
        other.push(2)
        other.push(1)
        assert bitenc == other

        other.push(1)
        assert bitenc != other

    def test_push_values_edge_empty(self):
        bitenc = BitEnc(2)
        bitenc.push_values(0, 1)
        assert bitenc.nr_symbols() == 0
