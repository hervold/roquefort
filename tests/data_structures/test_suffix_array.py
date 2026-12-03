"""Tests for the suffix array wrappers.

Mirrors the Rust tests in ``rust-bio/src/data_structures/suffix_array.rs``.
"""

import pytest

from roquefort import (
    Alphabet,
    Occ,
    bwt,
    less,
    lcp,
    sampled_suffix_array,
    shortest_unique_substrings,
    suffix_array,
)


class TestSuffixArray:
    def test_suffix_array_example(self):
        text = b"GCCTTAACATTATTACGCCTA$"
        pos = suffix_array(text)
        assert pos == [21, 20, 5, 6, 14, 11, 8, 7, 17, 1, 15, 18, 2, 16, 0, 19, 4, 13, 10, 3, 12, 9]

    def test_issue10_1(self):
        text = b"TGTGTGTGTG$"
        pos = suffix_array(text)
        assert pos == [10, 9, 7, 5, 3, 1, 8, 6, 4, 2, 0]

    def test_issue10_2(self):
        text = b"TGTGTGTG$"
        pos = suffix_array(text)
        assert pos == [8, 7, 5, 3, 1, 6, 4, 2, 0]

    def test_handles_sentinels_properly(self):
        reads = b"TACTCCGCTAGGGACACCTAAATAGATACTCGCAAAGGCGACTGATATATCCTTAGGTCGAAGAGATACCAGAGAAATAGTAGGTCTTAGGCTAGTCCTT$AAGGACTAGCCTAAGACCTACTATTTCTCTGGTATCTCTTCGACCTAAGGATATATCAGTCGCCTTTGCGAGTATCTATTTAGGTGTCCCTAGCGGAGTA$TAGGGACACCTAAATAGATACTCGCAAAGGCGACTGATATATCCTTAGGTCGAAGAGATACCAGAGAAATAGTAGGTCTTAGGCTAGTCCTTGTCCAGTA$TACTGGACAAGGACTAGCCTAAGACCTACTATTTCTCTGGTATCTCTTCGACCTAAGGATATATCAGTCGCCTTTGCGAGTATCTATTTAGGTGTCCCTA$ACGCACCCCGGCATTCGTCGACTCTACACTTAGTGGAACATACAAATTCGCTCGCAGGAGCGCCTCATACATTCTAACGCAGTGATCTTCGGCTGAGACT$AGTCTCAGCCGAAGATCACTGCGTTAGAATGTATGAGGCGCTCCTGCGAGCGAATTTGTATGTTCCACTAAGTGTAGAGTCGACGAATGCCGGGGTGCGT$"
        pos = suffix_array(reads)
        assert len(pos) == len(reads)

    def test_sorts_lexically(self):
        test_cases = [
            b"A$C$G$T$",
            b"A$A$T$T$",
            b"AA$GA$CA$TA$TC$TG$GT$GC$",
            b"AGCCAT$CAGCC$",
            b"GTAGGCCTAATTATAATCAGCGGACATTTCGTATTGCTCGGGCTGCCAGGATTTTAGCATCAGTAGCCGGGTAATGGAACCTCAAGAGGTCAGCGTCGAA$AATCAGCGGACATTTCGTATTGCTCGGGCTGCCAGGATTTTAGCATCAGTAGCCGGGTAATGGAACCTCAAGAGGTCAGCGTCGAATGGCTATTCCAATA$",
            b"GTAGGCCTAATTATAATCAGCGGACATTTCGTATTGCTCGGGCTGCCAGGATTTTAGCATCAGTAGCCGGGTAATGGAACCTCAAGAGGTCAGCGTCGAA$TTCGACGCTGACCTCTTGAGGTTCCATTACCCGGCTACTGATGCTAAAATCCTGGCAGCCCGAGCAATACGAAATGTCCGCTGATTATAATTAGGCCTAC$AATCAGCGGACATTTCGTATTGCTCGGGCTGCCAGGATTTTAGCATCAGTAGCCGGGTAATGGAACCTCAAGAGGTCAGCGTCGAATGGCTATTCCAATA$TATTGGAATAGCCATTCGACGCTGACCTCTTGAGGTTCCATTACCCGGCTACTGATGCTAAAATCCTGGCAGCCCGAGCAATACGAAATGTCCGCTGATT$",
        ]
        for text in test_cases:
            pos = suffix_array(text)
            for i in range(len(pos) - 1):
                cur = text[pos[i]:].split(b"$")[0] + b"$"
                nxt = text[pos[i + 1]:].split(b"$")[0] + b"$"
                assert cur <= nxt, f"positions {pos[i]} and {pos[i+1]} are out of order"

    def test_sampled_matches(self):
        text = b"GTAG$GCCTAAT$TATAATCAG$"
        alphabet = Alphabet(b"ACGTNacgtn")
        sa = suffix_array(text)
        bwt_ = bwt(text, sa)
        less_ = less(bwt_, alphabet)
        occ = Occ(bwt_, 3, alphabet)
        for rate in [2, 3, 5, 16]:
            sampled = sampled_suffix_array(text, bwt_, less_, occ, rate)
            for i in range(len(sa)):
                assert sa[i] == sampled.get(i), f"index {i} (rate {rate})"

    def test_lcp_example(self):
        text = b"GCCTTAACATTATTACGCCTA$"
        pos = suffix_array(text)
        lcp_array = lcp(text, pos)
        assert lcp_array[6] == 4
        assert lcp_array == [-1, 0, 1, 1, 2, 1, 4, 0, 1, 3, 1, 1, 2, 0, 4, 0, 2, 2, 2, 1, 3, 3, -1]

    def test_shortest_unique_substrings_example(self):
        text = b"GCTGCTA$"
        pos = suffix_array(text)
        lcp_array = lcp(text, pos)
        sus = shortest_unique_substrings(pos, lcp_array)
        assert sus == [4, 3, 2, 4, 3, 2, 1, 1]

    def test_shortest_unique_substrings_mismatch(self):
        with pytest.raises(ValueError):
            shortest_unique_substrings([0, 1], [1, 2, 3, 4])

    def test_empty_text(self):
        with pytest.raises(ValueError):
            suffix_array(b"")

    def test_lcp_length_mismatch(self):
        with pytest.raises(ValueError):
            lcp(b"ACGT$", [0, 1])
