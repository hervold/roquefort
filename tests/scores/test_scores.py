"""Tests for amino-acid substitution matrices (mirrors Rust tests in rust-bio's ``scores/``)."""

import pytest

from roquefort import blosum30, blosum45, blosum62, pam40, pam120, pam200, pam250


def test_blosum62():
    assert blosum62("H", "H") == 8
    assert blosum62("O", "*") == -4
    assert blosum62("A", "*") == -4
    assert blosum62("*", "*") == 1
    assert blosum62("X", "X") == -1
    assert blosum62("X", "Z") == -1


def test_blosum30():
    assert blosum30("H", "H") == 14
    assert blosum30("O", "*") == -7
    assert blosum30("A", "*") == -7
    assert blosum30("*", "*") == 1
    assert blosum30("X", "X") == -1
    assert blosum30("X", "Z") == 0


def test_blosum45():
    assert blosum45("H", "H") == 10
    assert blosum45("O", "*") == -5
    assert blosum45("A", "*") == -5
    assert blosum45("*", "*") == 1


def test_pam200():
    assert pam200("A", "A") == 3
    assert pam200("*", "*") == 1
    assert pam200("A", "*") == -9
    assert pam200("Y", "Z") == -5


def test_pam250():
    assert pam250("A", "A") == 2
    assert pam250("*", "*") == 1
    assert pam250("A", "*") == -8


def test_pam120():
    assert pam120("A", "A") == 3
    assert pam120("*", "*") == 1
    assert pam120("A", "*") == -8
    assert pam120("X", "X") == -2
    assert pam120("X", "Z") == -1


def test_pam40():
    assert pam40("A", "A") == 6
    assert pam40("*", "*") == 1
    assert pam40("A", "*") == -15
    assert pam40("X", "X") == -4
    assert pam40("X", "Z") == -4


def test_scores_bytes_and_str():
    assert blosum62(b"H", b"H") == 8
    assert blosum62("H", b"H") == 8
    assert pam250("E", "K") == pam250(b"E", b"K")


def test_scores_invalid_symbol():
    with pytest.raises(ValueError):
        blosum62("h", "H")  # lowercase is not valid
    with pytest.raises(ValueError):
        blosum62("H", "9")
    with pytest.raises(ValueError):
        blosum62("HH", "H")


def test_all_tables_consistent_for_diagonal():
    # identity scoring must be consistent within each table for H
    for table in (blosum30, blosum45, blosum62, pam40, pam120, pam200, pam250):
        assert table("H", "H") > 0
