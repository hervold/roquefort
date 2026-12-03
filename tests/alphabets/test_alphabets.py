"""Tests for sequence alphabets (mirrors Rust tests in rust-bio's ``alphabets/``)."""

import pytest

from roquefort import (
    dna_alphabet,
    dna_n_alphabet,
    dna_iupac_alphabet,
    dna_complement,
    dna_revcomp,
    dna_iupac_mask,
    rna_alphabet,
    rna_n_alphabet,
    rna_iupac_alphabet,
    rna_complement,
    rna_revcomp,
    protein_alphabet,
    protein_iupac_alphabet,
)


def test_dna_is_word():
    assert dna_alphabet().is_word(b"GATTACA")


def test_dna_is_no_word():
    assert not dna_alphabet().is_word(b"gaUUaca")


def test_dna_symbol_is_no_word():
    assert not dna_alphabet().is_word(b"#")


def test_dna_number_is_no_word():
    assert not dna_alphabet().is_word(b"42")


def test_dna_iupac_mask_is_the_union_of_the_denoted_bases():
    iupac_codes = [
        (b"A", 0b0001),
        (b"C", 0b0010),
        (b"G", 0b0100),
        (b"T", 0b1000),
        (b"R", 0b0101),  # A | G
        (b"Y", 0b1010),  # C | T
        (b"S", 0b0110),  # C | G
        (b"W", 0b1001),  # A | T
        (b"K", 0b1100),  # G | T
        (b"M", 0b0011),  # A | C
        (b"B", 0b1110),  # C | G | T
        (b"D", 0b1101),  # A | G | T
        (b"H", 0b1011),  # A | C | T
        (b"V", 0b0111),  # A | C | G
        (b"N", 0b1111),  # A | C | G | T
    ]
    for code, expected in iupac_codes:
        assert dna_iupac_mask(code[0]) == expected


def test_dna_iupac_mask_of_unknown_symbol_is_zero():
    for symbol in (b"Z", b"-", b"*", b" ", 0, 255):
        assert dna_iupac_mask(symbol[0] if isinstance(symbol, bytes) else symbol) == 0


def test_dna_complement():
    assert dna_complement(ord("A")) == ord("T")
    assert dna_complement(ord("c")) == ord("g")
    assert dna_complement(ord("N")) == ord("N")
    assert dna_complement(ord("Y")) == ord("R")
    assert dna_complement(ord("s")) == ord("s")


def test_dna_revcomp():
    assert dna_revcomp(b"ACGTN") == b"NACGT"
    assert dna_revcomp(b"GaTtaCA") == b"TGtaAtC"


def test_rna_is_word():
    assert rna_alphabet().is_word(b"GAUUACA")


def test_rna_is_no_word():
    assert not rna_alphabet().is_word(b"gaTTaca")


def test_rna_symbol_is_no_word():
    assert not rna_alphabet().is_word(b"#")


def test_rna_number_is_no_word():
    assert not rna_alphabet().is_word(b"42")


def test_rna_reverse_complement():
    assert rna_revcomp(b"GAUUACA") == b"UGUAAUC"


def test_rna_complement():
    assert rna_complement(ord("A")) == ord("U")
    assert rna_complement(ord("u")) == ord("a")


def test_protein_is_word():
    assert protein_alphabet().is_word(b"PRSkl")


def test_protein_is_no_word():
    assert not protein_alphabet().is_word(b"Bb")


def test_protein_symbol_is_no_word():
    assert not protein_alphabet().is_word(b"#")


def test_protein_number_is_no_word():
    assert not protein_alphabet().is_word(b"42")


def test_protein_iupac_contains_iupac_chars():
    assert protein_iupac_alphabet().is_word(b"XMN")


def test_dna_n_alphabet():
    alphabet = dna_n_alphabet()
    assert alphabet.is_word(b"ACGTN")
    assert not alphabet.is_word(b"ACGTZ")


def test_dna_iupac_alphabet():
    alphabet = dna_iupac_alphabet()
    assert alphabet.is_word(b"ACGTMRYSWK")


def test_rna_n_alphabet():
    alphabet = rna_n_alphabet()
    assert alphabet.is_word(b"ACGUN")


def test_rna_iupac_alphabet():
    alphabet = rna_iupac_alphabet()
    assert alphabet.is_word(b"ACGUM")
