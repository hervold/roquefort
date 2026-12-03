"""Tests for ORF finding (mirrors Rust tests in rust-bio's ``seq_analysis/orf.rs``)."""

import numpy as np
import pytest

from roquefort import OrfFinder


def basic_finder():
    return OrfFinder(["ATG"], ["TGA", "TAG", "TAA"], 5)


def test_no_orf():
    finder = basic_finder()
    sequence = b"ACGGCTAGAAAAGGCTAGAAAA"
    assert finder.find_all(sequence) == []


def test_one_orf_no_offset():
    finder = basic_finder()
    sequence = b"GGGATGGGGTGAGGG"
    orfs = finder.find_all(sequence)
    assert len(orfs) == 1
    assert orfs[0].start == 3
    assert orfs[0].end == 12
    assert orfs[0].offset == 0


def test_one_orf_with_offset():
    finder = basic_finder()
    sequence = b"AGGGATGGGGTGAGGG"
    orfs = finder.find_all(sequence)
    assert len(orfs) == 1
    assert orfs[0].start == 4
    assert orfs[0].end == 13
    assert orfs[0].offset == 1


def test_two_orfs_different_offsets():
    finder = basic_finder()
    sequence = b"ATGGGGTGAGGGGGATGGAAAAATAAG"
    orfs = finder.find_all(sequence)
    assert len(orfs) == 2
    assert (orfs[0].start, orfs[0].end, orfs[0].offset) == (0, 9, 0)
    assert (orfs[1].start, orfs[1].end, orfs[1].offset) == (14, 26, 2)


def test_three_nested_and_offset_orfs():
    finder = basic_finder()
    sequence = b"ATGGGGATGGGGGGATGGAAAAATAAGTAG"
    orfs = finder.find_all(sequence)
    assert len(orfs) == 3
    assert (orfs[0].start, orfs[0].end, orfs[0].offset) == (14, 26, 2)
    assert (orfs[1].start, orfs[1].end, orfs[1].offset) == (0, 30, 0)
    assert (orfs[2].start, orfs[2].end, orfs[2].offset) == (6, 30, 0)


def test_orf_at_min_len_boundary():
    finder = OrfFinder(["ATG"], ["TGA"], 6)
    orfs = finder.find_all(b"ATGTGA")
    assert len(orfs) == 1


def test_orf_numpy_input():
    finder = basic_finder()
    orfs = finder.find_all(np.array(list(b"GGGATGGGGTGAGGG"), dtype=np.uint8))
    assert len(orfs) == 1
    assert orfs[0].start == 3


def test_orf_sequence_property():
    finder = basic_finder()
    seq = b"ATGGGGATGGGGGGATGGAAAAATAAGTAG"
    orfs = finder.find_all(seq)
    # first ORF spans offset 2, start 14
    assert orfs[0].sequence(seq) == b"ATGGAAAAATAA"


def test_orf_length():
    finder = basic_finder()
    orfs = finder.find_all(b"GGGATGGGGTGAGGG")
    assert orfs[0].length() == 9


def test_orf_invalid_codons():
    with pytest.raises(ValueError):
        OrfFinder(["AT"], ["TGA"], 5)
    with pytest.raises(ValueError):
        OrfFinder([], ["TGA"], 5)
    with pytest.raises(ValueError):
        OrfFinder(["ATG"], [], 5)
