"""Tests for nearest-neighbor melting temperature (mirrors Rust tests in rust-bio's ``seq_analysis/melting_temp.rs``)."""

import pytest

from roquefort import TmNnParams, tm_nn


def test_tm_nn_simple():
    assert tm_nn(b"CGCTCAGAGACAAGCCGTTACAACGTAACC") == pytest.approx(63.05, abs=0.01)
    assert tm_nn(b"CGGGGCGGCCGGCCCGCCGG") == pytest.approx(74.11, abs=0.01)


def test_tm_nn_failures():
    with pytest.raises(ValueError):
        tm_nn(b"CGCTCAGAGACAAGCCGTTACAACGTAACC", c_sequence=b"A")


def test_tm_nn_dangling_ends():
    assert tm_nn(b"GTGTCCTCGAGT") == pytest.approx(34.79, abs=0.01)
    assert tm_nn(b"GTGTCCTCGAGT", c_sequence=b"CACAGGAGCTC") == pytest.approx(30.78, abs=0.01)


def test_tm_nn_shift():
    params = TmNnParams(shift=1)
    assert tm_nn(
        b"CGTTCCAAAGATGTGGGCATGAGCTTAC",
        c_sequence=b"TGCAAGGCTTCTACACCCGTACTCGAATGC",
        params=params,
    ) == pytest.approx(55.69, abs=0.01)


def test_tm_nn_negative_shift():
    params = TmNnParams(shift=-1)
    assert tm_nn(
        b"CGTAAGCTCATGCCCACATCTTCGGAACGT",
        c_sequence=b"CATTCGAGTACGGGTGTAGAAACCTTGC",
        params=params,
    ) == pytest.approx(54.63, abs=0.01)


def test_tm_nn_salt():
    assert tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC", params=TmNnParams(na=1.0)) == pytest.approx(41.99, abs=0.01)


def test_tm_nn_mg():
    assert tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC", params=TmNnParams(mg=10.0)) == pytest.approx(71.33, abs=0.01)


def test_tm_nn_k():
    assert tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC", params=TmNnParams(k=100.0)) == pytest.approx(65.86, abs=0.01)


def test_tm_nn_saltcorr():
    assert tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC") == pytest.approx(60.32, abs=0.01)
    assert tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC", params=TmNnParams(saltcorr=1)) == pytest.approx(54.27, abs=0.01)
    assert tm_nn(b"CGTTCCAAAGATGTGGGCATGAGCTTAC", params=TmNnParams(saltcorr=6)) == pytest.approx(59.78, abs=0.01)


def test_tm_nn_fail():
    with pytest.raises(ValueError):
        tm_nn(b"CAGCGGTCGGCTTAATGCCTCC", c_sequence=b"CATTCATCGTGACAGTGGACCA")


def test_tm_nn_weirdness():
    assert tm_nn(b"CACACACACACACACACACA") == pytest.approx(53.44, abs=0.01)
    assert tm_nn(
        b"CACACACACACACACACACA", c_sequence=b"ATATATATATATATATATAT"
    ) == pytest.approx(280.15, abs=0.01)


def test_negative_log():
    params = TmNnParams(
        mg=4.621312938289794,
        na=58.0,
        k=42.0,
        tris=74.0,
        dnac1=42.0,
        dnac2=92.0,
        dntps=84.0,
        saltcorr=6,
    )
    with pytest.raises(ValueError):
        tm_nn(b"CAAGAAGGCGAAAAGGTTCACTG", params=params)


def test_nn_table_tm_values():
    seq = b"CGTTCCAAAGATGTGGGCATGAGCTTAC"
    cases = [
        ("dna_nn1", 72.19),
        ("dna_nn2", 65.47),
        ("dna_nn3", 60.32),
        ("dna_nn4", 60.27),
        ("rna_nn1", 73.35),
        ("rna_nn2", 76.42),
        ("rna_nn3", 75.19),
        ("rna_dna_nn1", 58.45),
    ]
    for table, expected in cases:
        params = TmNnParams(nn_table=table)
        assert tm_nn(seq, params=params) == pytest.approx(expected, abs=0.01), table


def test_tm_nn_default_params_repr():
    params = TmNnParams()
    assert params.nn_table == "dna_nn3"
    assert params.de_table == "dna_de1"
    assert params.na == 50.0
    assert params.saltcorr == 5
    assert params.strict is True
    assert params.shift == 0


def test_tm_nn_params_setter():
    params = TmNnParams()
    params.na = 100.0
    params.nn_table = "dna_nn1"
    assert params.na == 100.0
    assert params.nn_table == "dna_nn1"


def test_tm_nn_invalid_nn_table():
    with pytest.raises(ValueError):
        TmNnParams(nn_table="not_a_table")
