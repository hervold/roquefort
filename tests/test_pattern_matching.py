"""Tests for the pattern matching wrappers.

These mirror the Rust tests in rust-bio's ``src/pattern_matching`` modules,
keeping the same test names and assertions where possible.
"""

import numpy as np
import pytest

from roquefort import (
    BNDM,
    BOM,
    Horspool,
    KMP,
    Myers,
    MyersBuilder,
    ShiftAnd,
    Ukkonen,
)

TEXT = b"dhjalkjwqnnnannanaflkjdklfj"
PATTERN = b"qnnnannan"


# ---------------------------------------------------------------------------
# KMP
# ---------------------------------------------------------------------------

class TestKMP:
    def test_find_all(self):
        assert KMP(PATTERN).find_all(TEXT) == [8]

    def test_find_all_at_start(self):
        assert KMP(b"dhjalk").find_all(TEXT) == [0]

    def test_empty_pattern_raises(self):
        with pytest.raises(ValueError):
            KMP(b"")

    def test_numpy_input(self):
        text = np.frombuffer(TEXT, dtype=np.uint8)
        pattern = np.frombuffer(PATTERN, dtype=np.uint8)
        assert KMP(pattern).find_all(text) == [8]


# ---------------------------------------------------------------------------
# Horspool
# ---------------------------------------------------------------------------

class TestHorspool:
    def test_find_all(self):
        assert Horspool(PATTERN).find_all(TEXT) == [8]

    def test_find_all_at_start(self):
        assert Horspool(b"dhjalk").find_all(TEXT) == [0]

    def test_empty_pattern_raises(self):
        with pytest.raises(ValueError):
            Horspool(b"")


# ---------------------------------------------------------------------------
# ShiftAnd
# ---------------------------------------------------------------------------

class TestShiftAnd:
    def test_find_all(self):
        assert ShiftAnd(PATTERN).find_all(TEXT) == [8]

    def test_issue_416(self):
        text = b"CCTTTTTTTTTTTTTTT"
        assert ShiftAnd(b"CC").find_all(text) == [0]

    def test_multiple_finds(self):
        assert ShiftAnd(b"CC").find_all(b"CCTCCTCC") == [0, 3, 6]

    def test_max_length_pattern(self):
        # 63 symbols is the longest supported pattern.
        pattern = b"A" * 63
        text = b"C" * 10 + pattern
        assert ShiftAnd(pattern).find_all(text) == [10]

    def test_too_long_pattern_raises(self):
        # 64 symbols would overflow the u64 masks; must be rejected.
        with pytest.raises(ValueError):
            ShiftAnd(b"A" * 64)


# ---------------------------------------------------------------------------
# BOM
# ---------------------------------------------------------------------------

class TestBOM:
    def test_find_all(self):
        assert BOM(PATTERN).find_all(TEXT) == [8]

    def test_find_all_at_start(self):
        assert BOM(b"dhjalk").find_all(TEXT) == [0]

    def test_empty_pattern_raises(self):
        with pytest.raises(ValueError):
            BOM(b"")


# ---------------------------------------------------------------------------
# BNDM
# ---------------------------------------------------------------------------

class TestBNDM:
    def test_find_all(self):
        assert BNDM(PATTERN).find_all(TEXT) == [8]

    def test_find_all_at_start(self):
        assert BNDM(b"dhjalk").find_all(TEXT) == [0]

    def test_max_length_pattern(self):
        pattern = b"A" * 63
        text = b"C" * 10 + pattern
        assert BNDM(pattern).find_all(text) == [10]

    def test_too_long_pattern_raises(self):
        with pytest.raises(ValueError):
            BNDM(b"A" * 64)


# ---------------------------------------------------------------------------
# Ukkonen
# ---------------------------------------------------------------------------

class TestUkkonen:
    def test_find_all_end(self):
        ukkonen = Ukkonen(allow_swaps=False, allow_indels=True)
        occ = ukkonen.find_all_end(b"TGAGCGT", b"ACCGTGGATGAGCGCCATAG", 1)
        assert occ == [(13, 1), (14, 1)]

    def test_find_start(self):
        ukkonen = Ukkonen(allow_swaps=False, allow_indels=True)
        pattern = b"ACCGT"
        assert ukkonen.find_all_end(pattern, b"ACCGTGGATGAGCGCCATAG", 1) == [(3, 1), (4, 0), (5, 1)]
        assert ukkonen.find_all_end(pattern, b"AACCGTGGATGAGCGCCATAG", 1) == [(4, 1), (5, 0), (6, 1)]

    def test_allow_indels_toggle_changes_matches(self):
        pattern = b"GATTACA"
        text = b"GATTTACA"

        with_indels = Ukkonen(allow_swaps=False, allow_indels=True)
        occ = with_indels.find_all_end(pattern, text, 1)
        assert (7, 1) in occ

        without_indels = Ukkonen(allow_swaps=False, allow_indels=False)
        occ = without_indels.find_all_end(pattern, text, 1)
        assert occ == []

    def test_swaps_toggle_changes_matches(self):
        pattern = b"ABCD"
        text = b"ABDC"

        without_swaps = Ukkonen(allow_swaps=False, allow_indels=False)
        assert without_swaps.find_all_end(pattern, text, 1) == []

        with_swaps = Ukkonen(allow_swaps=True, allow_indels=False)
        assert with_swaps.find_all_end(pattern, text, 1) == [(3, 1)]

    def test_swap_not_free_on_repeated_chars(self):
        pattern = b"AABA"
        text = b"ABAB"

        ukkonen = Ukkonen(allow_swaps=True, allow_indels=False)
        assert ukkonen.find_all_end(pattern, text, 1) == []
        assert ukkonen.find_all_end(pattern, text, 2) == [(3, 2)]

    def test_swaps_and_indels_together(self):
        pattern = b"ABCDE"
        text = b"ACBDEZ"

        ukkonen = Ukkonen(allow_swaps=True, allow_indels=True)
        occ = ukkonen.find_all_end(pattern, text, 2)
        assert (4, 1) in occ
        assert (5, 2) in occ

    def test_empty_pattern_raises(self):
        ukkonen = Ukkonen(allow_swaps=False, allow_indels=True)
        with pytest.raises(ValueError):
            ukkonen.find_all_end(b"", b"ACGT", 1)


# ---------------------------------------------------------------------------
# Myers
# ---------------------------------------------------------------------------

class TestMyers:
    def test_find_all_end(self):
        text = b"ACCGTGGATGAGCGCCATAG"
        pattern = b"GATGAGCGT"
        myers = Myers(pattern)
        assert myers.find_all_end(text, 1) == [(13, 1), (14, 1)]

    def test_distance(self):
        text = b"TGAGCNTA"
        pattern = b"TGAGCGT"

        myers = Myers(pattern)
        assert myers.distance(text) == 1

    def test_distance_with_wildcard(self):
        text = b"TGAGCNTA"
        pattern = b"TGAGCGT"

        builder = MyersBuilder()
        builder.text_wildcard(b"N"[0])
        myers = builder.build(pattern)
        assert myers.distance(text) == 0

    def test_distance_long(self):
        # The pattern of length 17 spans three u8 blocks in the `long` variant.
        text = b"ACCGTGGATGAGCGCCATAG"
        pattern = b"CGTGGACCAGCGCCATA"

        myers = Myers(pattern)
        assert myers.distance(text) == 2
        assert myers.find_best_end(text) == (18, 2)

    def test_full_position(self):
        text = b"CAGACATCTT"
        pattern = b"AGA"

        myers = Myers(pattern)
        assert myers.find_all(text, 1) == [(1, 3, 1), (1, 4, 0), (1, 5, 1), (3, 6, 1)]

    def test_find_best_end_no_matches_raises(self):
        # Rust panics via unwrap() when no match is found; we raise ValueError.
        myers = Myers(b"ZZZZ")
        with pytest.raises(ValueError):
            myers.find_best_end(b"")

    def test_distance_empty_text_raises(self):
        myers = Myers(b"TGAGCGT")
        with pytest.raises(ValueError):
            myers.distance(b"")

    def test_empty_pattern_raises(self):
        with pytest.raises(ValueError):
            Myers(b"")

    def test_too_long_pattern_raises(self):
        with pytest.raises(ValueError):
            Myers(b"A" * 65)

    def test_numpy_input(self):
        text = np.frombuffer(b"ACCGTGGATGAGCGCCATAG", dtype=np.uint8)
        pattern = np.frombuffer(b"GATGAGCGT", dtype=np.uint8)
        myers = Myers(pattern)
        assert myers.find_all_end(text, 1) == [(13, 1), (14, 1)]


class TestMyersBuilder:
    def test_ambig(self):
        pattern = b"TRRRCGTR"
        #           |||/|/||
        text = b"TGATCRTR"
        # Matching is asymmetric: R in pattern matches A and G in text,
        # but R in text is only matched by R.

        builder = MyersBuilder()
        builder.ambig(ord("R"), b"AG")
        myers = builder.build(pattern)
        assert myers.distance(text) == 2

    def test_ambig_called_multiple_times(self):
        pattern = b"TRRRCGTR"
        text = b"TGATCRTR"

        builder = MyersBuilder()
        builder.ambig(ord("R"), b"A")
        builder.ambig(ord("R"), b"G")
        myers = builder.build(pattern)
        assert myers.distance(text) == 2

    def test_text_wildcard(self):
        pattern = b"TGAGCGT"
        text = b"TGAGCNTA"

        builder = MyersBuilder()
        builder.text_wildcard(ord("N"))
        myers = builder.build(pattern)
        assert myers.distance(text) == 0

    def test_ambig_with_numpy_equivalents(self):
        pattern = b"TRRRCGTR"
        text = b"TGATCRTR"

        builder = MyersBuilder()
        builder.ambig(ord("R"), np.frombuffer(b"AG", dtype=np.uint8))
        myers = builder.build(pattern)
        assert myers.distance(text) == 2
