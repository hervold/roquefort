"""Tests for the SmallInts wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/smallints.rs``.
"""

import pytest

from roquefort import SmallInts


class TestSmallInts:
    def test_from_elem(self):
        si = SmallInts.from_elem(5, 10)
        assert len(si) == 10
        assert si.iter() == [5] * 10
        assert si.decompress() == [5] * 10

    def test_from_elem_too_large(self):
        with pytest.raises(ValueError):
            SmallInts.from_elem(255, 1)

    def test_with_capacity(self):
        si = SmallInts.with_capacity(10)
        assert len(si) == 0
        assert si.is_empty() is True

    def test_push_and_get(self):
        si = SmallInts()
        si.push(1)
        si.push(2)
        si.push(300)  # big int (>= 255)
        assert si.get(0) == 1
        assert si.get(1) == 2
        assert si.get(2) == 300
        assert si.get(3) is None
        assert si.decompress() == [1, 2, 300]

    def test_set(self):
        si = SmallInts()
        si.push(1)
        si.push(2)
        si.set(0, 42)
        assert si.get(0) == 42
        assert si.decompress() == [42, 2]

    def test_set_out_of_range(self):
        si = SmallInts()
        with pytest.raises(ValueError):
            si.set(0, 1)

    def test_small_and_big_values(self):
        si = SmallInts()
        # 254 is stored inline; 255 and above are stored as big ints.
        si.push(254)
        si.push(255)
        si.push(1000)
        assert si.decompress() == [254, 255, 1000]
        assert si.iter() == [254, 255, 1000]

    def test_eq(self):
        si = SmallInts()
        si.push(1)
        si.push(2)
        other = SmallInts()
        other.push(1)
        other.push(2)
        assert si == other

        other.push(3)
        assert si != other

    def test_len_and_is_empty(self):
        si = SmallInts()
        assert si.is_empty() is True
        assert len(si) == 0
        si.push(1)
        assert si.is_empty() is False
        assert len(si) == 1
        assert si.len() == 1
