"""Tests for the BWT wrappers.

Mirrors the Rust tests in ``rust-bio/src/data_structures/bwt.rs``.
"""

import pytest

from roquefort import Alphabet, Occ, WaveletMatrix, bwt, bwtfind, invert_bwt, less, suffix_array


class TestBWT:
    def test_bwtfind(self):
        text = b"cabca$"
        alphabet = Alphabet(b"abc$")
        pos = suffix_array(text)
        bwt_ = bwt(text, pos)
        bwtfind_ = bwtfind(bwt_, alphabet)
        assert bwtfind_ == [5, 0, 3, 4, 1, 2]

    def test_invert_bwt(self):
        text = b"cabca$"
        pos = suffix_array(text)
        bwt_ = bwt(text, pos)
        inverse = invert_bwt(bwt_)
        assert inverse == text

    def test_occ(self):
        bwt_ = bytes([1, 3, 3, 1, 2, 0])
        alphabet = Alphabet(bytes([0, 1, 2, 3]))
        occ = Occ(bwt_, 3, alphabet)
        assert occ.get(4, 2) == 1
        assert occ.get(4, 3) == 2

    def test_occwm(self):
        text = b"GCCTTAACATTATTACGCCTA$"
        alphabet = Alphabet(b"ACGTNacgtn")
        alphabet.insert(ord("$"))
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        occ = Occ(bwt_, 3, alphabet)
        wm = WaveletMatrix(bwt_)

        for c in [ord("A"), ord("C"), ord("G"), ord("T"), ord("$")]:
            for p in range(len(text)):
                assert occ.get(p, c) == wm.rank(c, p)

    def test_bwt_length_mismatch(self):
        with pytest.raises(ValueError):
            bwt(b"ACGT$", [0, 1])

    def test_invert_bwt_empty(self):
        with pytest.raises(ValueError):
            invert_bwt(b"")

    def test_less_empty_alphabet(self):
        with pytest.raises(ValueError):
            less(b"ACGT$", Alphabet(b""))

    def test_occ_k_zero(self):
        with pytest.raises(ValueError):
            Occ(b"ACGT$", 0, Alphabet(b"ACGT$"))

    def test_occ_out_of_range(self):
        occ = Occ(b"ACGT$", 3, Alphabet(b"ACGT$"))
        with pytest.raises(ValueError):
            occ.get(5, ord("A"))
