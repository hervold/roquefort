"""Tests for the FM-index and FMD-index wrappers.

Mirrors the Rust tests in ``rust-bio/src/data_structures/fmindex.rs``.
"""

import pytest

from roquefort import Alphabet, FMIndex, FMDIndex, Occ, bwt, less, suffix_array


def make_fm(text, k=3):
    alphabet = Alphabet(b"ACGTNacgtn")
    sa = suffix_array(text)
    bwt_ = bwt(text, sa)
    less_ = less(bwt_, alphabet)
    occ = Occ(bwt_, k, alphabet)
    return FMIndex(bwt_, less_, occ), sa


def revcomp(text):
    comp = {65: 84, 84: 65, 67: 71, 71: 67, 78: 78}
    return bytes(comp[c] for c in text[::-1])


class TestFMIndex:
    def test_fmindex(self):
        text = b"GCCTTAACATTATTACGCCTA$"
        fm, sa = make_fm(text)
        result = fm.backward_search(b"TTA")
        assert result.status == "complete"
        assert result.interval.occ(sa) == [3, 12, 9]

    def test_fmindex_not_found(self):
        text = b"TCCTTAACATTATTACTCCTA$"
        fm, sa = make_fm(text)
        result = fm.backward_search(b"TTG")
        assert result.status == "absent"
        assert result.interval is None
        assert result.interval is None or result.interval.occ(sa) == []

    def test_fmindex_backward_search_optimization(self):
        text = b"GATTACA$"
        pattern = text[:-1]
        fm, sa = make_fm(text)
        result = fm.backward_search(pattern)
        assert result.status == "complete"
        assert result.interval.occ(sa) == [0]

    def test_fmindex_backward_search_partial_match(self):
        text = b"GATTACA$"
        pattern = b"GTACA"
        fm, sa = make_fm(text)
        result = fm.backward_search(pattern)
        assert result.status == "partial"
        assert result.matched_len == 4
        assert result.interval.occ(sa) == [3]

    def test_fmindex_backward_search_smallest_symbol_no_panic(self):
        text = b"AAA\0"
        alphabet = Alphabet(b"\0A")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        fm = FMIndex(bwt_, less_, occ)

        result = fm.backward_search(b"A\0\0")
        assert result.status in ("absent", "partial")


class TestFMDIndex:
    def test_smems(self):
        orig_text = b"GCCTTAACAT"
        revcomp_text = revcomp(orig_text)
        text = orig_text + b"$" + revcomp_text + b"$"

        alphabet = Alphabet(b"ACGTNacgtn")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        fm = FMIndex(bwt_, less_, occ)
        fmd = FMDIndex(fm)

        intervals = fmd.smems(b"AA", 0, 0)
        assert len(intervals) == 1
        assert intervals[0].forward().occ(sa) == [5, 16]
        assert intervals[0].revcomp().occ(sa) == [3, 14]
        assert intervals[0].pattern_position() == 0
        assert intervals[0].smem_len() == 2

        intervals = fmd.smems(b"CTTAA", 1, 0)
        assert len(intervals) == 1
        assert intervals[0].forward().occ(sa) == [2]
        assert intervals[0].revcomp().occ(sa) == [14]
        assert intervals[0].pattern_position() == 0
        assert intervals[0].smem_len() == 5

        intervals = fmd.smems(b"CTTAA", 1, 7)
        assert intervals == []

    def test_all_smems(self):
        text = b"ATTCGGGG$CCCCGAAT$"
        alphabet = Alphabet(b"ACGTNacgtn")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        fm = FMIndex(bwt_, less_, occ)
        fmd = FMDIndex(fm)

        intervals = fmd.all_smems(b"ATTGGGG", 0)
        assert len(intervals) == 2
        solutions = [[0, 14, 0, 3], [4, 9, 3, 4]]
        for interval, solution in zip(intervals, solutions):
            forward_positions = interval.forward().occ(sa)
            revcomp_positions = interval.revcomp().occ(sa)
            assert forward_positions[0] == solution[0]
            assert revcomp_positions[0] == solution[1]
            assert interval.pattern_position() == solution[2]
            assert interval.smem_len() == solution[3]

    def test_init_interval(self):
        text = b"ACGT$TGCA$"
        alphabet = Alphabet(b"ACGTNacgtn")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        fm = FMIndex(bwt_, less_, occ)
        fmd = FMDIndex(fm)

        pattern = b"T"
        interval = fmd.init_interval_with(pattern[0])

        assert interval.forward().occ(sa) == [3, 5]
        assert interval.revcomp().occ(sa) == [8, 0]

        empty = fmd.init_interval()
        extended = fmd.backward_ext(empty, pattern[0])
        assert extended.forward().occ(sa) == interval.forward().occ(sa)
        assert extended.revcomp().occ(sa) == interval.revcomp().occ(sa)
        extended = fmd.forward_ext(empty, pattern[0])
        assert extended.forward().occ(sa) == interval.forward().occ(sa)
        assert extended.revcomp().occ(sa) == interval.revcomp().occ(sa)

    def test_smems_pattern_out_of_range(self):
        text = b"GCCTTAACAT$ATGTTAAGGC$"
        alphabet = Alphabet(b"ACGTNacgtn")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        fm = FMIndex(bwt_, less_, occ)
        fmd = FMDIndex(fm)
        with pytest.raises(ValueError):
            fmd.smems(b"AA", 5, 0)


class TestFMIndexOccLess:
    def test_occ_and_less(self):
        text = b"GCCTTAACATTATTACGCCTA$"
        fm, sa = make_fm(text)
        assert fm.occ(0, ord("G")) == 0
        assert fm.less(ord("G")) == 13

    def test_occ_matches_occ_table(self):
        text = b"GCCTTAACATTATTACGCCTA$"
        alphabet = Alphabet(b"ACGTNacgtn")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        fm = FMIndex(bwt_, less_, occ)
        for p in range(len(text)):
            for c in [ord("A"), ord("C"), ord("G"), ord("T")]:
                assert fm.occ(p, c) == occ.get(p, c)
        for c in [ord("A"), ord("C"), ord("G"), ord("T")]:
            assert fm.less(c) == less_[c]
