"""Tests for the wavelet matrix wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/wavelet_matrix.rs``.
"""

import pytest

from roquefort import WaveletMatrix


class TestWaveletMatrix:
    def test_wm_rank_firstpos(self):
        text = b"476532101417"
        wm = WaveletMatrix(text)
        assert wm.rank(ord("4"), 0) == 1

    def test_wm_rank_lastpos(self):
        text = b"476532101417"
        wm = WaveletMatrix(text)
        assert wm.rank(ord("7"), len(text) - 1) == 2

    def test_wm_rank_1(self):
        text = b"476532101417"
        wm = WaveletMatrix(text)
        assert wm.rank(ord("0"), 6) == 0
        assert wm.rank(ord("0"), 7) == 1
        assert wm.rank(ord("0"), 8) == 1

    def test_wm_rank_2(self):
        text = b"476532101417"
        wm = WaveletMatrix(text)
        assert wm.rank(ord("4"), 8) == 1
        assert wm.rank(ord("4"), 9) == 2
        assert wm.rank(ord("4"), 10) == 2

    def test_wm_rank_all(self):
        text = b"476532101417"
        wm = WaveletMatrix(text)
        ranks = [
            [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3],
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2],
        ]
        alphabet = b"01234567"
        for i, c in enumerate(alphabet):
            for p in range(len(text)):
                assert wm.rank(c, p) == ranks[i][p]

    def test_wm_rank_alldna(self):
        text = b"AAGCTC$$CATTNGA"
        wm = WaveletMatrix(text)
        ranks = [
            [1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4],
            [0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3],
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2],
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 3, 3, 3, 3],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2],
        ]
        alphabet = b"ACGTN$"
        for i, c in enumerate(alphabet):
            for p in range(len(text)):
                assert wm.rank(c, p) == ranks[i][p]

    def test_wm_rank_overflow(self):
        text = b"476532101417"
        wm = WaveletMatrix(text)
        with pytest.raises(ValueError):
            wm.rank(ord("4"), len(text))

    def test_wm_invalid_symbol(self):
        with pytest.raises(ValueError):
            WaveletMatrix(b"\xFF\xFF")

    def test_wm_empty_text(self):
        with pytest.raises(ValueError):
            WaveletMatrix(b"")
