"""Tests for str/bytes echo semantics (phase 7).

Every sequence argument accepted by the wrapper may be a ``str``; derived
results then echo the argument's kind: ``str`` in → ``str`` out,
buffer-protocol in → ``bytes`` out. ``str`` arguments are validated as ASCII
up front (else ``ValueError``).
"""

import numpy as np
import pytest

from roquefort import (
    Alphabet,
    Aligner,
    Alignment,
    DNAMotif,
    ProtMotif,
    QGramIndex,
    OrfFinder,
    Scoring,
    bwt,
    dna_revcomp,
    hash_kmers,
    invert_bwt,
    rna_revcomp,
    suffix_array,
    hamming,
    levenshtein,
    KMP,
    FastaRecord,
    FastaReader,
    FastqRecord,
    FastqReader,
    FastxRecord,
    FastxReader,
)


def match_mismatch(gap_open=-5, gap_extend=-1, match=1, mismatch=-1):
    return Scoring.match_mismatch(
        match_score=match,
        mismatch_score=mismatch,
        gap_open=gap_open,
        gap_extend=gap_extend,
    )


# ---------------------------------------------------------------------------
# str in → str out, bytes in → bytes out (module-level functions)
# ---------------------------------------------------------------------------

class TestRevcomp:
    def test_dna_revcomp_str(self):
        assert dna_revcomp("ACGTN") == "NACGT"
        assert isinstance(dna_revcomp("ACGTN"), str)

    def test_dna_revcomp_bytes(self):
        assert dna_revcomp(b"ACGTN") == b"NACGT"
        assert isinstance(dna_revcomp(b"ACGTN"), bytes)

    def test_dna_revcomp_numpy(self):
        out = dna_revcomp(np.frombuffer(b"ACGTN", dtype=np.uint8))
        assert out == b"NACGT"
        assert isinstance(out, bytes)

    def test_rna_revcomp_str(self):
        assert rna_revcomp("GAUUACA") == "UGUAAUC"
        assert isinstance(rna_revcomp("GAUUACA"), str)

    def test_non_ascii_str_raises(self):
        with pytest.raises(ValueError):
            dna_revcomp("ACGΩT")
        with pytest.raises(ValueError):
            rna_revcomp("ACGΩT")


class TestHashKmers:
    def test_str_keys(self):
        out = hash_kmers("ACGTACGT", 3)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"ACG", "CGT", "GTA", "TAC"}
        assert all(isinstance(k, str) for k in out)

    def test_bytes_keys(self):
        out = hash_kmers(b"ACGTACGT", 3)
        assert all(isinstance(k, bytes) for k in out)
        assert set(out.keys()) == {b"ACG", b"CGT", b"GTA", b"TAC"}


class TestBwt:
    def test_bwt_str(self):
        text = "cabca$"
        pos = suffix_array(text)
        out = bwt(text, pos)
        assert out == "accab$"
        assert isinstance(out, str)

    def test_bwt_bytes(self):
        text = b"cabca$"
        pos = suffix_array(text)
        out = bwt(text, pos)
        assert out == b"accab$"
        assert isinstance(out, bytes)

    def test_invert_bwt_str(self):
        text = "cabca$"
        pos = suffix_array(text)
        out = invert_bwt(bwt(text, pos))
        assert out == text
        assert isinstance(out, str)

    def test_invert_bwt_bytes(self):
        text = b"cabca$"
        pos = suffix_array(text)
        out = invert_bwt(bwt(text, pos))
        assert out == text
        assert isinstance(out, bytes)


# ---------------------------------------------------------------------------
# Alignment echo
# ---------------------------------------------------------------------------

class TestAlignmentEcho:
    def test_x_y_str(self):
        x = "ACCGTGGAT"
        y = "AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert isinstance(alignment.x, str)
        assert isinstance(alignment.y, str)
        assert alignment.x == "----ACCGTGGAT"
        assert alignment.y == "AAAAACCGTTGAT"

    def test_x_y_bytes(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert isinstance(alignment.x, bytes)
        assert isinstance(alignment.y, bytes)

    def test_mixed_echo(self):
        x = "ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert isinstance(alignment.x, str)
        assert isinstance(alignment.y, bytes)


# ---------------------------------------------------------------------------
# Motif echo (all-str rule)
# ---------------------------------------------------------------------------

class TestMotifEcho:
    def test_dna_motif_all_str(self):
        motif = DNAMotif.from_seqs(["ATGC", "ATGC"], pseudos=[0.0, 0.0, 0.0, 0.0])
        out = motif.degenerate_consensus()
        assert isinstance(out, str)
        assert out == "ATGC"

    def test_dna_motif_all_bytes(self):
        motif = DNAMotif.from_seqs([b"ATGC", b"ATGC"], pseudos=[0.0, 0.0, 0.0, 0.0])
        out = motif.degenerate_consensus()
        assert isinstance(out, bytes)
        assert out == b"ATGC"

    def test_dna_motif_mixed(self):
        motif = DNAMotif.from_seqs(["ATGC", b"ATGC"], pseudos=[0.0, 0.0, 0.0, 0.0])
        out = motif.degenerate_consensus()
        assert isinstance(out, bytes)

    def test_prot_motif_all_str(self):
        motif = ProtMotif.from_seqs(["MKL", "MKL"])
        out = motif.degenerate_consensus()
        assert isinstance(out, str)


# ---------------------------------------------------------------------------
# Alphabet.is_word accepts str (returns bool, no echo)
# ---------------------------------------------------------------------------

class TestAlphabet:
    def test_is_word_str(self):
        alphabet = Alphabet("ACGT")
        assert alphabet.is_word("ACGT") is True

    def test_is_word_bytes(self):
        alphabet = Alphabet(b"ACGT")
        assert alphabet.is_word(b"ACGT") is True


# ---------------------------------------------------------------------------
# Non-echoing functions accept str
# ---------------------------------------------------------------------------

class TestNonEchoFunctionsAcceptStr:
    def test_kmp(self):
        assert KMP("qnnnannan").find_all("dhjalkjwqnnnannanaflkjdklfj") == [8]

    def test_hamming(self):
        assert hamming("ACGT", "ACGA") == 1

    def test_levenshtein(self):
        assert levenshtein("ACGT", "ACGG") == 1


# ---------------------------------------------------------------------------
# QGramIndex echo
# ---------------------------------------------------------------------------

class TestQGramIndexEcho:
    def test_text_str(self):
        index = QGramIndex(3, "ACGGCTGAGATGAT", Alphabet("ACGTacgt"))
        out = index.text()
        assert isinstance(out, str)
        assert out == "ACGGCTGAGATGAT"

    def test_text_bytes(self):
        index = QGramIndex(3, b"ACGGCTGAGATGAT", Alphabet(b"ACGTacgt"))
        out = index.text()
        assert isinstance(out, bytes)

    def test_get_text_str(self):
        index = QGramIndex(3, "ACGGCTGAGATGAT", Alphabet("ACGTacgt"))
        matches = index.exact_matches("GCTGA")
        assert len(matches) == 2
        text = matches[0].get_text("ACGGCTGAGATGAT")
        assert isinstance(text, str)

    def test_get_text_bytes(self):
        index = QGramIndex(3, b"ACGGCTGAGATGAT", Alphabet(b"ACGTacgt"))
        matches = index.exact_matches(b"GCTGA")
        assert len(matches) == 2
        text = matches[0].get_text(b"ACGGCTGAGATGAT")
        assert isinstance(text, bytes)


# ---------------------------------------------------------------------------
# ORF echo
# ---------------------------------------------------------------------------

class TestOrfEcho:
    def test_sequence_str(self):
        finder = OrfFinder(["ATG"], ["TGA", "TAG", "TAA"], 5)
        seq = "GGGATGGGGTGAGGG"
        orfs = finder.find_all(seq)
        assert len(orfs) == 1
        out = orfs[0].sequence(seq)
        assert isinstance(out, str)
        assert out == "ATGGGGTGA"

    def test_sequence_bytes(self):
        finder = OrfFinder(["ATG"], ["TGA", "TAG", "TAA"], 5)
        seq = b"GGGATGGGGTGAGGG"
        orfs = finder.find_all(seq)
        out = orfs[0].sequence(seq)
        assert isinstance(out, bytes)
        assert out == b"ATGGGGTGA"


# ---------------------------------------------------------------------------
# Record echo
# ---------------------------------------------------------------------------

class TestFastaRecordEcho:
    def test_ctor_str(self):
        record = FastaRecord("id", None, "ACGT")
        assert isinstance(record.seq, str)
        assert record.seq == "ACGT"

    def test_ctor_bytes(self):
        record = FastaRecord("id", None, b"ACGT")
        assert isinstance(record.seq, bytes)

    def test_setter_str(self):
        record = FastaRecord("id", None, b"ACGT")
        record.seq = "ACGT"
        assert isinstance(record.seq, str)
        assert record.seq == "ACGT"

    def test_file_derived_bytes(self):
        records = FastaReader(b">id\nACGT\n").records()
        assert isinstance(records[0].seq, bytes)

    def test_eq_ignores_echo(self):
        assert FastaRecord("id", None, "ACGT") == FastaRecord("id", None, b"ACGT")

    def test_str_and_repr(self):
        record = FastaRecord("id", "desc", "ACGT")
        assert "ACGT" in str(record)
        assert "ACGT" in repr(record)


class TestFastqRecordEcho:
    def test_ctor_str(self):
        record = FastqRecord("id", None, "ACGT", "!!!!")
        assert isinstance(record.seq, str)
        assert isinstance(record.qual, str)

    def test_ctor_bytes(self):
        record = FastqRecord("id", None, b"ACGT", b"!!!!")
        assert isinstance(record.seq, bytes)
        assert isinstance(record.qual, bytes)

    def test_setter_str(self):
        record = FastqRecord("id", None, b"ACGT", b"!!!!")
        record.seq = "ACGT"
        assert isinstance(record.seq, str)
        assert isinstance(record.qual, bytes)

    def test_file_derived_bytes(self):
        records = FastqReader(b"@id\nACGT\n+\n!!!!\n").records()
        assert isinstance(records[0].seq, bytes)
        assert isinstance(records[0].qual, bytes)

    def test_eq_ignores_echo(self):
        assert FastqRecord("id", None, "ACGT", "!!!!") == FastqRecord("id", None, b"ACGT", b"!!!!")


class TestFastxRecordEcho:
    def test_ctor_str(self):
        record = FastxRecord("id", None, "ACGT", "!!!!")
        assert isinstance(record.seq, str)
        assert isinstance(record.qual, str)

    def test_ctor_bytes(self):
        record = FastxRecord("id", None, b"ACGT", b"!!!!")
        assert isinstance(record.seq, bytes)
        assert isinstance(record.qual, bytes)

    def test_file_derived_bytes(self):
        records = FastxReader(b"@id\nACGT\n+\n!!!!\n").records()
        assert isinstance(records[0].seq, bytes)
        assert isinstance(records[0].qual, bytes)

    def test_to_fasta_propagates_echo(self):
        record = FastxRecord("id", None, "ACGT", "!!!!")
        out = record.to_fasta()
        assert isinstance(out.seq, str)

    def test_to_fastq_propagates_echo(self):
        record = FastxRecord("id", None, "ACGT", "!!!!")
        out = record.to_fastq()
        assert isinstance(out.seq, str)
        assert isinstance(out.qual, str)

    def test_to_fastq_default_qual_bytes(self):
        # FASTA record converted to FASTQ: default qual is bytes (ASCII fill).
        record = FastxRecord("id", None, "ACGT")
        out = record.to_fastq()
        assert isinstance(out.seq, str)
        assert isinstance(out.qual, bytes)
        assert out.qual == b"!!!!"

    def test_eq_ignores_echo(self):
        assert FastxRecord("id", None, "ACGT", "!!!!") == FastxRecord("id", None, b"ACGT", b"!!!!")
