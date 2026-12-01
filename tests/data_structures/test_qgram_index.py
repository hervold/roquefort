"""Tests for the QGramIndex wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/qgram_index.rs``.
"""

import pytest

from roquefort import Alphabet, QGramIndex

TEXT = b"ACGGCTGAGATGAT"
DNA = b"ACGTacgt"


def dna_alphabet():
    return Alphabet(DNA)


def qgram_of(q, text, alphabet=DNA):
    """Encode the q-gram in `text` the way rust-bio's RankTransform does."""
    bits = (len(alphabet) - 1).bit_length()
    ranks = {c: i for i, c in enumerate(alphabet)}
    qgram = 0
    for c in text:
        qgram = ((qgram << bits) | ranks[c]) & ((1 << (q * bits)) - 1)
    return qgram


class TestQGramIndex:
    def test_qgram_matches(self):
        index = QGramIndex(3, TEXT, dna_alphabet())
        qgram = qgram_of(3, b"TGA")
        assert index.qgram_matches(qgram) == [5, 10]

    def test_qgram_with_max_count(self):
        index = QGramIndex.with_max_count(3, TEXT, dna_alphabet(), 1)
        qgram = qgram_of(3, b"TGA")
        # Pruned: count 2 > max_count 1.
        assert index.qgram_matches(qgram) == []

    def test_qgram_with_max_count_index_0(self):
        index = QGramIndex.with_max_count(3, b"AAAAA", dna_alphabet(), 1)
        qgram = qgram_of(3, b"AAA")
        # Pruned: count 3 > max_count 1.
        assert index.qgram_matches(qgram) == []

    def test_qgram_sizeof_pos(self):
        index = QGramIndex(3, b"AAAAA", dna_alphabet())
        qgram = qgram_of(3, b"AAA")
        assert index.qgram_matches(qgram) == [0, 1, 2]

    def test_matches(self):
        index = QGramIndex(3, TEXT, dna_alphabet())

        # A fully matching pattern.
        matches = index.matches(b"GCTG", 1)
        assert len(matches) == 1
        m = matches[0]
        assert m.pattern().start == 0
        assert m.pattern().end == 4
        assert m.text().start == 3
        assert m.text().end == 7
        assert m.count() == 2

        # A pattern that matches in one position on two disjoint q-grams.
        matches = index.matches(b"GCTAAGA", 2)
        assert len(matches) == 1
        m = matches[0]
        assert m.pattern().start == 0
        assert m.pattern().end == 7
        assert m.text().start == 3
        assert m.text().end == 10
        assert m.count() == 2

    def test_exact_matches(self):
        index = QGramIndex(3, TEXT, dna_alphabet())

        pattern = b"GCTGA"
        exact_matches = index.exact_matches(pattern)
        assert len(exact_matches) == 2
        for m in exact_matches:
            assert m.get_text(TEXT) == pattern[m.pattern().start:m.pattern().end]

        # A pattern that matches in one position on two disjoint q-grams.
        pattern = b"GCTAAGA"
        matches = index.exact_matches(pattern)
        assert len(matches) == 2
        assert matches[0].pattern().start == 0
        assert matches[0].pattern().end == 3
        assert matches[0].text().start == 3
        assert matches[0].text().end == 6
        assert matches[1].pattern().start == 4
        assert matches[1].pattern().end == 7
        assert matches[1].text().start == 7
        assert matches[1].text().end == 10

    def test_exact_matches_self(self):
        index = QGramIndex(3, TEXT, dna_alphabet())
        exact_matches = index.exact_matches(TEXT)
        assert len(exact_matches) > 0

    def test_q_and_text(self):
        index = QGramIndex(3, TEXT, dna_alphabet())
        assert index.q() == 3
        assert index.text() == TEXT

    def test_invalid_q(self):
        with pytest.raises(ValueError):
            QGramIndex(0, TEXT, dna_alphabet())

    def test_text_symbol_not_in_alphabet(self):
        with pytest.raises(ValueError):
            QGramIndex(3, b"ACGTX", dna_alphabet())

    def test_pattern_symbol_not_in_alphabet(self):
        index = QGramIndex(3, TEXT, dna_alphabet())
        with pytest.raises(ValueError):
            index.matches(b"XYZ", 1)
        with pytest.raises(ValueError):
            index.exact_matches(b"XYZ")

    def test_qgram_too_large(self):
        # 8 symbols -> 3 bits; q * 3 > 64 requires q > 21.
        with pytest.raises(ValueError):
            QGramIndex(22, TEXT, dna_alphabet())
