"""Tests for PSSM motif matching (mirrors Rust tests in rust-bio's ``pattern_matching/pssm/``)."""

import numpy as np
import pytest

from roquefort import DNAMotif, ProtMotif


def test_simple_pssm():
    # mirrors simple_pssm in dnamotif.rs
    pssm = DNAMotif.from_seqs([b"AAAA", b"TTTT", b"GGGG", b"CCCC"])
    for row in pssm.scores():
        assert row == pytest.approx([0.25, 0.25, 0.25, 0.25])


def test_find_motif():
    # mirrors find_motif in dnamotif.rs
    pssm = DNAMotif.from_seqs([b"ATGC"])
    scored_pos = pssm.score(b"GGGGATGCGGGG")
    assert scored_pos.loc == 4
    assert scored_pos.sum == pytest.approx(1.0, abs=1e-6)


def test_info_content():
    # mirrors test_info_content in dnamotif.rs
    pssm = DNAMotif.from_seqs([b"AAAA"], pseudos=[0.0, 0.0, 0.0, 0.0])
    assert pssm.info_content() == pytest.approx(8.0, abs=1e-6)


def test_mono_err():
    # mirrors test_mono_err in dnamotif.rs
    pssm = DNAMotif.from_seqs([b"ATGC"])
    with pytest.raises(ValueError):
        pssm.score(b"AAAAXAAAAAAAAA")


def test_inconsistent_len():
    # mirrors test_inconsist_err in dnamotif.rs
    with pytest.raises(ValueError):
        DNAMotif.from_seqs([b"AAAA", b"TTTT", b"C"], pseudos=[0.0, 0.0, 0.0, 0.0])


def test_empty_motif():
    with pytest.raises(ValueError):
        DNAMotif.from_seqs([])


def test_invalid_pseudos():
    with pytest.raises(ValueError):
        DNAMotif.from_seqs([b"AAAA"], pseudos=[0.0, 0.0])


def test_degenerate_consensus_same_bases():
    # mirrors test_degenerate_consensus_same_bases
    pssm = DNAMotif.from_seqs([b"ATGC", b"ATGC"], pseudos=[0.0, 0.0, 0.0, 0.0])
    assert pssm.degenerate_consensus() == b"ATGC"


def test_degenerate_consensus_two_bases():
    # mirrors test_degenerate_consensus_two_bases
    pssm = DNAMotif.from_seqs([b"AAACCG", b"CGTGTT"], pseudos=[0.0, 0.0, 0.0, 0.0])
    assert pssm.degenerate_consensus() == b"MRWSYK"


def test_degenerate_consensus_three_bases():
    # mirrors test_degenerate_consensus_three_bases
    pssm = DNAMotif.from_seqs([b"AAAC", b"CCGG", b"GTTT"], pseudos=[0.0, 0.0, 0.0, 0.0])
    assert pssm.degenerate_consensus() == b"VHDB"


def test_degenerate_consensus_n():
    # mirrors test_degenerate_consensus_n
    pssm = DNAMotif.from_seqs([b"AAAA", b"GGGG", b"CCCC", b"TTTT"])
    assert pssm.degenerate_consensus() == b"NNNN"


def test_degenerate_input():
    # mirrors test_degenerate_input
    pssm = DNAMotif.from_seqs([b"ATMC"], pseudos=[0.0, 0.0, 0.0, 0.0])
    assert pssm.degenerate_consensus() == b"ATMC"


def test_dna_motif_numpy_seqs():
    seqs = [np.array(list(b"AAAA"), dtype=np.uint8), np.array(list(b"TTTT"), dtype=np.uint8)]
    pssm = DNAMotif.from_seqs(seqs)
    assert pssm.len() == 4


def test_prot_motif_info_content():
    # mirrors test_info_content in protmotif.rs
    import math

    pssm = ProtMotif.from_seqs([b"AAAA"], pseudos=[0.0] * 20)
    # mirrors the Rust test: get_bits() * 4 positions, where bits = log2(20)
    assert pssm.info_content() == pytest.approx(math.log2(20) * 4.0, abs=0.01)


def test_prot_motif_mono_err():
    # mirrors test_mono_err in protmotif.rs
    pssm = ProtMotif.from_seqs([b"ARGN"])
    with pytest.raises(ValueError):
        pssm.score(b"AAAABAAAAAAAAA")


def test_prot_motif_inconsistent_len():
    # mirrors test_inconsist_err in protmotif.rs
    with pytest.raises(ValueError):
        ProtMotif.from_seqs([b"NNNNN", b"RRRRR", b"C"], pseudos=[0.0] * 20)


def test_prot_motif_degenerate_consensus_same_bases():
    # mirrors test_degenerate_consensus_same_bases
    pssm = ProtMotif.from_seqs([b"QVTYNDSA", b"QVTYNDSA"], pseudos=[0.0] * 20)
    assert pssm.degenerate_consensus() == b"QVTYNDSA"


def test_prot_motif_degenerate_consensus_x():
    # mirrors test_degenerate_consensus_x
    pssm = ProtMotif.from_seqs([b"QVTYNDSA", b"ASDNYTVQ"], pseudos=[0.0] * 20)
    assert pssm.degenerate_consensus() == b"XXXXXXXX"


def test_prot_motif_basic():
    pssm = ProtMotif.from_seqs([b"ACD", b"ACD"])
    assert pssm.len() == 3
    assert pssm.min_score < pssm.max_score


def test_prot_motif_invalid_monomer_raises_value_error():
    # rust-bio panics on invalid protein monomers in from_seqs; the wrapper
    # converts these into ValueError (regression test).
    for bad in b"*BJOUZ":
        with pytest.raises(ValueError):
            ProtMotif.from_seqs([bytes([bad])])


def test_prot_motif_lowercase_valid():
    pssm = ProtMotif.from_seqs([b"acde"])
    assert pssm.len() == 4
