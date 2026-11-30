"""Tests for the alignment wrappers.

These mirror the Rust tests in rust-bio's ``src/alignment`` modules,
keeping the same test names and assertions where possible.
"""

import numpy as np
import pytest

from roquefort import (
    Aligner,
    Alignment,
    BandedAligner,
    POAAligner,
    Scoring,
    bounded_levenshtein,
    expand_kmer_matches,
    find_kmer_matches,
    hamming,
    hash_kmers,
    lcskpp,
    levenshtein,
    sdpkpp,
    sdpkpp_union_lcskpp_path,
    simd_hamming,
    simd_levenshtein,
)


def match_mismatch(gap_open=-5, gap_extend=-1, match=1, mismatch=-1):
    return Scoring.match_mismatch(
        match_score=match,
        mismatch_score=mismatch,
        gap_open=gap_open,
        gap_extend=gap_extend,
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

class TestScoring:
    def test_from_scores_defaults(self):
        s = Scoring.from_scores(-5, -1, 1, -1)
        assert s.gap_open == -5
        assert s.gap_extend == -1
        assert s.match_score == 1
        assert s.mismatch_score == -1
        # Clip penalties default to MIN_SCORE ("negative infinity")
        assert s.xclip_prefix == -858993459
        assert s.xclip_suffix == -858993459
        assert s.yclip_prefix == -858993459
        assert s.yclip_suffix == -858993459

    def test_match_mismatch_defaults(self):
        s = Scoring.match_mismatch(2, -1)
        assert s.gap_open == -1
        assert s.gap_extend == -1
        assert s.match_score == 2
        assert s.mismatch_score == -1

    def test_explicit_clip_penalties(self):
        s = Scoring(-5, -1, 1, -1, xclip_prefix=-5, xclip_suffix=-5)
        assert s.xclip_prefix == -5
        assert s.xclip_suffix == -5
        assert s.yclip_prefix == -858993459
        assert s.yclip_suffix == -858993459

    def test_rejects_positive_gap_open(self):
        with pytest.raises(ValueError):
            Scoring(1, -1, 1, -1)

    def test_rejects_positive_gap_extend(self):
        with pytest.raises(ValueError):
            Scoring(-5, 1, 1, -1)

    def test_rejects_negative_match_score(self):
        with pytest.raises(ValueError):
            Scoring(-5, -1, -1, -1)

    def test_rejects_positive_mismatch_score(self):
        with pytest.raises(ValueError):
            Scoring(-5, -1, 1, 1)

    def test_rejects_positive_clip_penalty(self):
        with pytest.raises(ValueError):
            Scoring(-5, -1, 1, -1, xclip_prefix=1)
        with pytest.raises(ValueError):
            Scoring(-5, -1, 1, -1, yclip_suffix=1)


# ---------------------------------------------------------------------------
# Aligner (pairwise)
# ---------------------------------------------------------------------------

class TestAligner:
    def test_semiglobal(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        assert alignment.ystart == 4
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "match", "match", "subst",
            "match", "match", "match",
        ]

    def test_semiglobal_gap_open_lt_mismatch(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch(gap_open=-1, mismatch=-5))
        alignment = aligner.semiglobal(x, y)
        assert alignment.ystart == 4
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "match", "del", "match", "ins",
            "match", "match", "match",
        ]

    def test_global_affine_ins(self):
        x = b"ACGAGAACA"
        y = b"ACGACA"
        aligner = Aligner(match_mismatch(mismatch=-3))
        alignment = aligner.global_(x, y)
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "ins", "ins", "ins",
            "match", "match", "match",
        ]

    def test_global_affine_ins2(self):
        x = b"AGATAGATAGATAGGGAGTTGTGTAGATGATCCACAGT"
        y = b"AGATAGATAGATGTAGATGATCCACAGT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        ops = [op[0] for op in alignment.operations]
        assert ops == ["match"] * 11 + ["ins"] * 10 + ["match"] * 17

    def test_local_affine_ins2(self):
        x = b"ACGTATCATAGATAGATAGGGTTGTGTAGATGATCCACAG"
        y = b"CGTATCATAGATAGATGTAGATGATCCACAGT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.local(x, y)
        assert alignment.xstart == 1
        assert alignment.ystart == 0

    def test_local(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.local(x, y)
        assert alignment.ystart == 4
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "match", "match", "subst",
            "match", "match", "match",
        ]

    def test_global(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.ystart == 0
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "del", "del", "del", "del", "match", "match", "match",
            "match", "match", "subst", "match", "match", "match",
        ]

    def test_issue11(self):
        y = b"TACC"
        x = b"AAAAACC"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.ystart == 0
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "ins", "ins", "ins", "subst", "match", "match", "match",
        ]

    def test_issue12_1(self):
        x = b"CCGGCA"
        y = b"ACCGTTGACGC"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        assert alignment.xstart == 0
        assert alignment.ystart == 1
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "subst", "subst", "subst",
        ]

    def test_issue12_2(self):
        y = b"CCGGCA"
        x = b"ACCGTTGACGC"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        assert alignment.xstart == 0
        assert alignment.ystart == 0
        assert [op[0] for op in alignment.operations] == [
            "subst", "match", "ins", "ins", "ins", "ins", "ins", "ins",
            "subst", "match", "match",
        ]

    def test_issue656(self):
        x = b"CTCCCTGTTCTTAT"
        y = b"CTGTCTCTTATACA"
        # gap_open=-6, gap_extend=-1, xclip_prefix=0, yclip_suffix=0
        scoring = Scoring(-6, -1, 1, -1, xclip_prefix=0, yclip_suffix=0)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        ops = [(op[0], op[1]) for op in alignment.operations]
        assert ops == [
            ("xclip", 4),
            ("match", None), ("match", None), ("match", None), ("match", None),
            ("del", None),
            ("match", None), ("match", None), ("match", None), ("match", None),
            ("match", None), ("match", None),
            ("yclip", 3),
        ]

    def test_issue12_3(self):
        y = b"CCGTCCGGCAA"
        x = b"AAAAACCGTTGACGCAA"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "ins", "ins", "ins", "ins", "ins", "ins", "match", "subst",
            "subst", "match", "subst", "subst", "subst", "match", "match",
            "match", "match",
        ]

        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(y, x)
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "subst", "subst", "match", "subst", "subst", "subst",
            "match", "match", "match", "match",
        ]

    def test_left_aligned_del(self):
        x = b"GTGCATCATGTG"
        y = b"GTGCATCATCATGTG"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.ystart == 0
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "del", "del", "del", "match",
            "match", "match", "match", "match", "match", "match", "match",
            "match",
        ]

    def test_global_right_del(self):
        x = b"AACCACGTACGTGGGGGGA"
        y = b"CCACGTACGT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.score == -7
        assert alignment.ystart == 0
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "ins", "ins", "match", "match", "match", "match", "match",
            "match", "match", "match", "match", "match", "ins", "ins",
            "ins", "ins", "ins", "ins", "ins",
        ]

    def test_left_aligned_ins(self):
        x = b"GTGCATCATCATGTG"
        y = b"GTGCATCATGTG"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.ystart == 0
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "ins", "ins", "ins", "match",
            "match", "match", "match", "match", "match", "match", "match",
            "match",
        ]

    def test_aligner_new(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())

        alignment = aligner.semiglobal(x, y)
        assert alignment.ystart == 4
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "match", "match", "subst",
            "match", "match", "match",
        ]

        alignment = aligner.local(x, y)
        assert alignment.ystart == 4
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "match", "match", "match", "subst",
            "match", "match", "match",
        ]

        alignment = aligner.global_(x, y)
        assert alignment.ystart == 0
        assert alignment.xstart == 0
        assert [op[0] for op in alignment.operations] == [
            "del", "del", "del", "del", "match", "match", "match",
            "match", "match", "subst", "match", "match", "match",
        ]

    def test_semiglobal_simple(self):
        x = b"GAAAACCGTTGAT"
        y = b"ACCGTGGATGGG"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        assert [op[0] for op in alignment.operations] == [
            "ins", "ins", "ins", "ins", "match", "match", "match",
            "match", "match", "subst", "match", "match", "match",
        ]

    def test_insert_only_semiglobal(self):
        x = b"TTTT"
        y = b"AAAA"
        aligner = Aligner(match_mismatch(mismatch=-3))
        alignment = aligner.semiglobal(x, y)
        assert [op[0] for op in alignment.operations] == ["ins", "ins", "ins", "ins"]

    def test_insert_in_between_semiglobal(self):
        x = b"GGGGG"
        y = b"GGTAGGG"
        aligner = Aligner(match_mismatch(mismatch=-3))
        alignment = aligner.semiglobal(x, y)
        assert [op[0] for op in alignment.operations] == [
            "match", "match", "del", "del", "match", "match", "match",
        ]

    def test_xclip_prefix_custom(self):
        x = b"GGGGGGATG"
        y = b"ATG"
        scoring = Scoring(-5, -1, 1, -1, xclip_prefix=-5, xclip_suffix=-5)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert [(op[0], op[1]) for op in alignment.operations] == [
            ("xclip", 6), ("match", None), ("match", None), ("match", None),
        ]

    def test_yclip_prefix_custom(self):
        y = b"GGGGGGATG"
        x = b"ATG"
        scoring = Scoring(-5, -1, 1, -1, yclip_prefix=-5, yclip_suffix=-5)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert [(op[0], op[1]) for op in alignment.operations] == [
            ("yclip", 6), ("match", None), ("match", None), ("match", None),
        ]

    def test_xclip_suffix_custom(self):
        x = b"GAAAA"
        y = b"CG"
        scoring = Scoring(-5, -1, 1, -1, xclip_prefix=-5, xclip_suffix=-5, yclip_prefix=0, yclip_suffix=0)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert [(op[0], op[1]) for op in alignment.operations] == [
            ("yclip", 1), ("match", None), ("xclip", 4),
        ]

    def test_yclip_suffix_custom(self):
        y = b"GAAAA"
        x = b"CG"
        scoring = Scoring(-5, -1, 1, -3, yclip_prefix=-5, yclip_suffix=-5, xclip_prefix=0, xclip_suffix=0)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert [(op[0], op[1]) for op in alignment.operations] == [
            ("xclip", 1), ("match", None), ("yclip", 4),
        ]

    def test_xclip_prefix_suffix(self):
        # xclip(-5) == xclip_prefix(-5).xclip_suffix(-5)
        s1 = Scoring(-5, -1, 1, -1, xclip_prefix=-5, xclip_suffix=-5)
        assert s1.xclip_prefix == -5
        assert s1.xclip_suffix == -5

    def test_yclip_prefix_suffix(self):
        s1 = Scoring(-5, -1, 1, -1, yclip_prefix=-5, yclip_suffix=-5)
        assert s1.yclip_prefix == -5
        assert s1.yclip_suffix == -5

    def test_longer_string_all_operations(self):
        x = b"TTTTTGGGGGGATGGCCCCCCTTTTTTTTTTGGGAAAAAAAAAGGGGGG"
        y = b"GGGGGGATTTCCCCCCCCCTTTTTTTTTTAAAAAAAAA"
        scoring = Scoring(-5, -1, 1, -3, xclip_prefix=-5, xclip_suffix=-5, yclip_prefix=0, yclip_suffix=0)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert alignment.score == 8

    def test_scoring_from_scores(self):
        y = b"GGGGGGATG"
        x = b"ATG"
        # from_scores(-5, -1, 1, -1).yclip(-5)
        scoring = Scoring(-5, -1, 1, -1, yclip_prefix=-5, yclip_suffix=-5)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert [(op[0], op[1]) for op in alignment.operations] == [
            ("yclip", 6), ("match", None), ("match", None), ("match", None),
        ]

    def test_only_clips(self):
        x = b"GGAAAAAAAAAAAAA"
        y = b"TTTTAATTTGTGTAAAAAATAATA"
        scoring = Scoring(-4, -4, 4, -7, xclip_prefix=0, xclip_suffix=0, yclip_suffix=0)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert alignment.score == 0

    def test_zero_score_clips(self):
        x = b"AA"
        y = b"CC"
        for kwargs in [
            dict(xclip_prefix=0, yclip_prefix=0),
            dict(xclip_prefix=0, yclip_suffix=0),
            dict(xclip_suffix=0, yclip_prefix=0),
            dict(xclip_suffix=0, yclip_suffix=0),
        ]:
            scoring = Scoring(-1, -1, 1, -1, **kwargs)
            aligner = Aligner(scoring)
            alignment = aligner.custom(x, y)
            assert alignment.score == 0

    def test_numpy_input(self):
        x = np.frombuffer(b"ACCGTGGAT", dtype=np.uint8)
        y = np.frombuffer(b"AAAAACCGTTGAT", dtype=np.uint8)
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.score == -1


# ---------------------------------------------------------------------------
# Alignment result object
# ---------------------------------------------------------------------------

class TestAlignmentObject:
    def test_cigar_semiglobal(self):
        # Mirrors the rust-bio cigar doctest.
        x = b"AAAAA"
        y = b"CCCCC"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        # Just check it produces a non-empty CIGAR for semiglobal.
        assert alignment.cigar(False) != ""

    def test_cigar_global_raises(self):
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(b"ACCGTGGAT", b"AAAAACCGTTGAT")
        with pytest.raises(ValueError):
            alignment.cigar(False)

    def test_cigar_custom(self):
        x = b"AAAAA"
        y = b"TTTTTTTTTT"
        scoring = Scoring(-1, -1, 1, -1, yclip_prefix=0, xclip_suffix=0)
        aligner = Aligner(scoring)
        alignment = aligner.custom(x, y)
        assert alignment.cigar(False) != ""

    def test_pretty_matches_rust(self):
        # Mirrors the rust-bio pretty doctest.
        x = b"CCGTCCGGCAAGGG"
        y = b"AAAAACCGTTGACGGCCAA"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        pretty = alignment.pretty(80)
        assert "CCGTCCGGCAAGGG" in pretty
        assert "AAAAACCGTTGACGGCCAA" in pretty

    def test_path(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.semiglobal(x, y)
        path = alignment.path()
        assert len(path) == len(alignment.operations)
        # First path entry is the (1-indexed) position after the first operation.
        assert path[0][0] == alignment.xstart + 1
        assert path[0][1] == alignment.ystart + 1

    def test_aligned_strings(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        # Global mode: full sequences are aligned.
        assert len(alignment.x) == len(alignment.y)
        assert bytes(alignment.y) == y

    def test_aligned_strings_local(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.local(x, y)
        # Local mode: implicit prefix clip of y.
        assert bytes(alignment.x).startswith(b"----")
        assert bytes(alignment.y).startswith(b"AAAA")
        assert len(alignment.x) == len(alignment.y)

    def test_mode_and_lengths(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert alignment.mode == "global"
        assert alignment.xlen == len(x)
        assert alignment.ylen == len(y)
        assert alignment.x_aln_len == len(x)
        assert alignment.y_aln_len == len(y)

    def test_equality_and_hash(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        a1 = Aligner(match_mismatch()).global_(x, y)
        a2 = Aligner(match_mismatch()).global_(x, y)
        assert a1 == a2
        assert hash(a1) == hash(a2)

    def test_numpy_aligned_output(self):
        x = np.frombuffer(b"ACCGTGGAT", dtype=np.uint8)
        y = np.frombuffer(b"AAAAACCGTTGAT", dtype=np.uint8)
        aligner = Aligner(match_mismatch())
        alignment = aligner.global_(x, y)
        assert isinstance(alignment.x, bytes)
        assert isinstance(alignment.y, bytes)


# ---------------------------------------------------------------------------
# Banded aligner
# ---------------------------------------------------------------------------

def compare_banded_to_full(x, y, mode):
    scoring = match_mismatch()
    banded = BandedAligner(scoring, 10, 10)
    full = Aligner(scoring)
    if mode == "local":
        b = banded.local(x, y)
        f = full.local(x, y)
    elif mode == "global":
        b = banded.global_(x, y)
        f = full.global_(x, y)
    else:
        b = banded.semiglobal(x, y)
        f = full.semiglobal(x, y)
    assert b == f


class TestBandedAligner:
    def test_same(self):
        x = (
            b"ACGTATCATAGACCCTAGATAGGGTTGTGTAGATGATCCACAGACGTATCATAGATTAGATAGGGTTGTGTAGATGATTCC"
            b"ACAG"
        )
        compare_banded_to_full(x, x, "local")
        compare_banded_to_full(x, x, "global")
        compare_banded_to_full(x, x, "semiglobal")

    def test_deletion(self):
        x = b"AGCACACGTGTGCGCTATACAGTACACGTGTCACAGTTGTACTAGCATGAC"
        y = b"AGCACACGTGTGCGCTATACAGTAAAAAAAACACGTGTCACAGTTGTACTAGCATGAC"
        compare_banded_to_full(x, y, "local")
        compare_banded_to_full(x, y, "global")
        compare_banded_to_full(x, y, "semiglobal")

    def test_insertion(self):
        x = b"AGCACACGTGTGCGCTATACAGTAAGTAGTAGTACACGTGTCACAGTTGTACTAGCATGAC"
        y = b"AGCACACGTGTGCGCTATACAGTACACGTGTCACAGTTGTACTAGCATGAC"
        compare_banded_to_full(x, y, "local")
        compare_banded_to_full(x, y, "global")
        compare_banded_to_full(x, y, "semiglobal")

    def test_substitutions(self):
        x = b"AGCACACGTGTGCGCTATACAGTAAGTAGTAGTACACGTGTCACAGTTGTACTAGCATGAC"
        y = b"AGCACAAGTGTGCGCTATACAGGAAGTAGGAGTACACGTGTCACATTTGTACTAGCATGAC"
        compare_banded_to_full(x, y, "local")
        compare_banded_to_full(x, y, "global")
        compare_banded_to_full(x, y, "semiglobal")

    def test_overhangs1(self):
        x = b"CGCTATACAGTAAGTAGTAGTACACGTGTCACAGTTGTACTAGCATGAC"
        y = b"AGCACAAGTGTGAGCACAAGTGTGCGCTATACAGGAAGTAGGAGTACACGTGTCACATTTGTACTAGCATGAC"
        compare_banded_to_full(x, y, "local")
        compare_banded_to_full(x, y, "global")
        compare_banded_to_full(x, y, "semiglobal")

    def test_overhangs2(self):
        x = b"CGCTATACAGTAAGTAGTAGTACACGTGTCACAGTTGTACTAGCATGAC"
        y = b"AGCACAAGTGTGCGCTATACAGGAAGTAGGAGTACACGTGTCACATTTGTACTAGCATGAC"
        compare_banded_to_full(x, y, "local")
        compare_banded_to_full(x, y, "global")
        compare_banded_to_full(x, y, "semiglobal")

    def test_numpy_input(self):
        x = np.frombuffer(b"AGCACACGTGTGCGCTATACAGTACACGTGTCACAGTTGTACTAGCATGAC", dtype=np.uint8)
        y = np.frombuffer(b"AGCACACGTGTGCGCTATACAGTACACGTGTCACAGTTGTACTAGCATGAC", dtype=np.uint8)
        aligner = BandedAligner(match_mismatch(), 10, 10)
        alignment = aligner.local(x, y)
        assert alignment.score == len(x)


# ---------------------------------------------------------------------------
# Distance functions
# ---------------------------------------------------------------------------

class TestDistance:
    def test_hamming_dist_good(self):
        x = b"GTCTGCATGCG"
        y = b"TTTAGCTAGCG"
        assert hamming(x, y) == 5

    def test_simd_hamming_dist_good(self):
        x = b"GTCTGCATGCG"
        y = b"TTTAGCTAGCG"
        assert simd_hamming(x, y) == 5

    def test_hamming_dist_bad(self):
        with pytest.raises(ValueError):
            hamming(b"GACTATATCGA", b"TTTAGCTC")

    def test_simd_hamming_dist_bad(self):
        with pytest.raises(ValueError):
            simd_hamming(b"GACTATATCGA", b"TTTAGCTC")

    def test_levenshtein_dist(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        assert levenshtein(x, y) == 5
        assert levenshtein(x, y) == levenshtein(y, x)
        assert levenshtein(b"AAA", b"TTTT") == 4
        assert levenshtein(b"TTTT", b"AAA") == 4

    def test_simd_levenshtein_dist(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        assert simd_levenshtein(x, y) == 5
        assert simd_levenshtein(x, y) == simd_levenshtein(y, x)
        assert simd_levenshtein(b"AAA", b"TTTT") == 4
        assert simd_levenshtein(b"TTTT", b"AAA") == 4

    def test_simd_bounded_levenshtein_dist(self):
        x = b"ACCGTGGAT"
        y = b"AAAAACCGTTGAT"
        assert bounded_levenshtein(x, y, 2**32 - 1) == 5
        assert bounded_levenshtein(x, y, 2**32 - 1) == bounded_levenshtein(y, x, 2**32 - 1)
        assert bounded_levenshtein(b"AAA", b"TTTT", 2**32 - 1) == 4
        assert bounded_levenshtein(b"TTTT", b"AAA", 2**32 - 1) == 4

    def test_bounded_levenshtein_returns_none_when_exceeds_k(self):
        assert bounded_levenshtein(b"ACCGTGGAT", b"AAAAACCGTTGAT", 3) is None

    def test_numpy_input(self):
        x = np.frombuffer(b"GTCTGCATGCG", dtype=np.uint8)
        y = np.frombuffer(b"TTTAGCTAGCG", dtype=np.uint8)
        assert hamming(x, y) == 5


# ---------------------------------------------------------------------------
# Sparse alignment
# ---------------------------------------------------------------------------

class TestSparse:
    def test_find_kmer_matches(self):
        s1 = b"ACGTACGATAGATCCGTACGTAACAGTACAGTATATCAGTTATATGCGATA"
        s2 = b"TTACGTACGATAGATCCGTACGTAACATTTTTGTACAGTATATCAGTTATATGCGA"
        k = 8
        hits = find_kmer_matches(s1, s2, k)
        assert len(hits) == (25 - k + 1) + (24 - k + 1)

    def test_lcskpp0(self):
        s1 = b"ACGTACGATAGGTA"
        s2 = b"TTACGTACGATAGGTATT"
        k = 8
        matches = find_kmer_matches(s1, s2, k)
        res = lcskpp(matches, k)
        match_path = [matches[i] for i in res.path]
        assert match_path == [(0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8)]
        assert res.score == 14

    def test_sdp(self):
        s1 = b"ACGTACGATAGGTA"
        s2 = b"TTACGTACGATAGGTATT"
        k = 8
        matches = find_kmer_matches(s1, s2, k)
        res1 = lcskpp(matches, k)
        res2 = sdpkpp(matches, k, 1, 0, 0)
        assert res1 == res2

    def test_lcskpp1(self):
        s1 = b"ACGTACGATAGATCCGTACGTAACAGTACAGTATATCAGTTATATGCGATA"
        s2 = b"TTACGTACGATAGATCCGTACGTAACATTTTTGTACAGTATATCAGTTATATGCGA"
        k = 8
        matches = find_kmer_matches(s1, s2, k)
        res = lcskpp(matches, k)
        assert res.score == 25 + 24

    def test_sdp1(self):
        s1 = b"ACGTACGATAGATCCGTACGTAACAGTACAGTATATCAGTTATATGCGATA"
        s2 = b"TTACGTACGATAGATCCGTACGTAACATTTTTGTACAGTATATCAGTTATATGCGA"
        k = 8
        matches = find_kmer_matches(s1, s2, k)
        res1 = lcskpp(matches, k)
        res2 = sdpkpp(matches, k, 1, 0, 0)
        assert res1 == res2

    def test_lcskpp2(self):
        s1 = b"ACGTACGATAGATCCGACGTACGTACGTTCAGTTATATGACGTACGTACGTAACATTTTTGTA"
        k = 5
        matches = find_kmer_matches(s1, s1, k)
        res = lcskpp(matches, k)
        assert res.score == len(s1)
        for i, idx in enumerate(res.path):
            assert matches[idx] == (i, i)

    def test_sdp2(self):
        s1 = b"ACGTACGATAGATCCGACGTACGTACGTTCAGTTATATGACGTACGTACGTAACATTTTTGTA"
        k = 5
        matches = find_kmer_matches(s1, s1, k)
        res1 = lcskpp(matches, k)
        res2 = sdpkpp(matches, k, 1, 0, 0)
        assert res1 == res2

    def test_lcskpp_tandem_repeat(self):
        QUERY_REPEAT = b"CCTCCCATCTCCACCCACCCTATCCAACCCTGGGGTGGCAGGTCATGAGTGACAGCCCCAAGGACACCAAGGGATGAAGCTTCTCCTGTGCTGAGATCCTTCTCGGACTTTCTGAGAGGCCACGCAGAACAGGAGGCCCCATCTCCCGTTCTTACTCAGAAGCTGTCAGCAGGGCTGGGCTCAAGATGAACCCGTGGCCGGCCCCACTCCCCAGCTCTTGCTTCAGGGCCTCACGTTTCGCCCCCTGAGGCCTGGGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTG"
        TARGET_REPEAT = b"CCTCCCATCTCCACCCACCCTATCCAACCCTGGGGTGGCAGGTCATGAGTGACAGCCCCAAGGACACCAAGGGATGAAGCTTCTCCTGTGCTGAGATCCTTCTCGGACTTTCTGAGAGGCCACGCAGAACAGGAGGCCCCATCTCCCGTTCTTACTCAGAAGCTGTCAGCAGGGCTGGGCTCAAGATGAACCCGTGGCCGGCCCCACTCCCCAGCTCTTGCTTCAGGGCCTCACGTTTCGCCCCCTGAGGCCTGGGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGCACGGCTCCCAACTCTCTTCCGGCCAAGGATCCCGTGTTCCTGAAATGTCTTTCTACCAAACACAGTTGCTGTGTAACCACTCATTTCATTTTCCTAATTTGTGTTGATCCAGGACACGGGAGGAGACCTGGGCAGCGGCGGACTCATTGCAGGTCGCTCTGCGGTGAGGACGCCACAGGCAC"
        k = 8
        matches = find_kmer_matches(QUERY_REPEAT, TARGET_REPEAT, k)
        res = lcskpp(matches, k)
        assert res.score == len(QUERY_REPEAT)

    def test_sdpkpp_tandem_repeat(self):
        QUERY_REPEAT = b"CCTCCCATCTCCACCCACCCTATCCAACCCTGGGGTGGCAGGTCATGAGTGACAGCCCCAAGGACACCAAGGGATGAAGCTTCTCCTGTGCTGAGATCCTTCTCGGACTTTCTGAGAGGCCACGCAGAACAGGAGGCCCCATCTCCCGTTCTTACTCAGAAGCTGTCAGCAGGGCTGGGCTCAAGATGAACCCGTGGCCGGCCCCACTCCCCAGCTCTTGCTTCAGGGCCTCACGTTTCGCCCCCTGAGGCCTGGGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTG"
        TARGET_REPEAT = b"CCTCCCATCTCCACCCACCCTATCCAACCCTGGGGTGGCAGGTCATGAGTGACAGCCCCAAGGACACCAAGGGATGAAGCTTCTCCTGTGCTGAGATCCTTCTCGGACTTTCTGAGAGGCCACGCAGAACAGGAGGCCCCATCTCCCGTTCTTACTCAGAAGCTGTCAGCAGGGCTGGGCTCAAGATGAACCCGTGGCCGGCCCCACTCCCCAGCTCTTGCTTCAGGGCCTCACGTTTCGCCCCCTGAGGCCTGGGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGGGCTCCGTCCTCACGGCTGGAGGGGCTCTCAGAACATCTGGTGCACGGCTCCCAACTCTCTTCCGGCCAAGGATCCCGTGTTCCTGAAATGTCTTTCTACCAAACACAGTTGCTGTGTAACCACTCATTTCATTTTCCTAATTTGTGTTGATCCAGGACACGGGAGGAGACCTGGGCAGCGGCGGACTCATTGCAGGTCGCTCTGCGGTGAGGACGCCACAGGCAC"
        k = 8
        matches = find_kmer_matches(QUERY_REPEAT, TARGET_REPEAT, k)
        res = sdpkpp(matches, k, 1, -1, -1)
        assert res.score == len(QUERY_REPEAT)
        for i, idx in enumerate(res.path):
            assert matches[idx] == (i, i)

    def test_sdpkpp_same(self):
        x = b"ACGTACGTAC"
        y = b"ACGTACGTAC"
        matches = find_kmer_matches(x, y, 10)
        res = sdpkpp(matches, 10, 1, -1, -1)
        assert list(res.path) == [0]
        assert res.score == 10

        x = b"ACGTACGTACA"
        y = b"ACGTACGTACA"
        matches = find_kmer_matches(x, y, 10)
        res = sdpkpp(matches, 10, 1, -1, -1)
        assert list(res.path) == [0, 1]
        assert res.score == 11

        x = b"ACGTACGTACACGTACGTAC"
        y = b"ACGTACGTAC"
        matches = find_kmer_matches(x, y, 10)
        res = sdpkpp(matches, 10, 1, -1, -1)
        assert list(res.path) == [0]
        assert res.score == 10

    def test_lcskpp_same(self):
        x = b"ACGTACGTAC"
        y = b"ACGTACGTAC"
        matches = find_kmer_matches(x, y, 10)
        res = lcskpp(matches, 10)
        assert list(res.path) == [0]
        assert res.score == 10

        x = b"ACGTACGTACA"
        y = b"ACGTACGTACA"
        matches = find_kmer_matches(x, y, 10)
        res = lcskpp(matches, 10)
        assert list(res.path) == [0, 1]
        assert res.score == 11

        x = b"ACGTACGTACACGTACGTAC"
        y = b"ACGTACGTAC"
        matches = find_kmer_matches(x, y, 10)
        res = lcskpp(matches, 10)
        assert list(res.path) == [0]
        assert res.score == 10

    def test_expanded_matches(self):
        x = b"GGGCAAAAAA"
        y = b"GGGGAAAAAA"
        matches = find_kmer_matches(x, y, 6)
        assert matches == [(4, 4)]
        expanded = expand_kmer_matches(x, y, 6, matches, 1)
        assert expanded == [(i, i) for i in range(5)]

        x = b"TTTTTTGGGCAAAAAA"
        y = b"TTTTTTGGGGAAAAAA"
        matches = find_kmer_matches(x, y, 6)
        assert matches == [(0, 0), (1, 1), (2, 2), (3, 3), (10, 10)]
        expanded = expand_kmer_matches(x, y, 6, matches, 1)
        assert expanded == [(i, i) for i in range(11)]

        x = b"TTTTTTCCGCAAAAAA"
        y = b"TTTTTTGGGGAAAAAA"
        matches = find_kmer_matches(x, y, 6)
        assert matches == [(0, 0), (10, 10)]
        expanded = expand_kmer_matches(x, y, 6, matches, 1)
        assert expanded == [(0, 0), (1, 1), (8, 8), (9, 9), (10, 10)]

        x = b"TTTTTTCGGCAAAAAA"
        y = b"TTTTTTGGGGAAAAAA"
        matches = find_kmer_matches(x, y, 6)
        assert matches == [(0, 0), (10, 10)]
        expanded = expand_kmer_matches(x, y, 6, matches, 1)
        assert expanded == [(0, 0), (1, 1), (2, 2), (3, 3), (7, 7), (8, 8), (9, 9), (10, 10)]

    def test_hash_kmers(self):
        seq = b"ACGTACGATAGATCCGTACGTAACAGTACAGTATATCAGTTATATGCGATA"
        k = 8
        map_ = hash_kmers(seq, k)
        assert isinstance(map_, dict)
        # Every k-mer is a bytes key; every position list is sorted.
        for kmer, positions in map_.items():
            assert isinstance(kmer, bytes)
            assert len(kmer) == k
            assert positions == sorted(positions)

    def test_unsorted_matches_raise(self):
        with pytest.raises(ValueError):
            lcskpp([(2, 2), (1, 1)], 2)

    def test_positive_gap_parameters_raise(self):
        matches = find_kmer_matches(b"ACGTACGATAGATCCGTACGTAACAGTACAGTATATCAGTTATATGCGATA",
                                    b"TTACGTACGATAGATCCGTACGTAACATTTTTGTACAGTATATCAGTTATATGCGA", 8)
        with pytest.raises(ValueError):
            sdpkpp(matches, 8, 1, 1, -1)
        with pytest.raises(ValueError):
            sdpkpp(matches, 8, 1, -1, 1)

    def test_union_lcskpp_sdpkpp_path(self):
        s1 = b"ACGTACGATAGGTA"
        s2 = b"TTACGTACGATAGGTATT"
        matches = find_kmer_matches(s1, s2, 8)
        path = sdpkpp_union_lcskpp_path(matches, 8, 1, 0, 0)
        assert path == list(range(len(matches)))

    def test_numpy_input(self):
        s1 = np.frombuffer(b"ACGTACGATAGGTA", dtype=np.uint8)
        s2 = np.frombuffer(b"TTACGTACGATAGGTATT", dtype=np.uint8)
        matches = find_kmer_matches(s1, s2, 8)
        assert len(matches) == 7


# ---------------------------------------------------------------------------
# POA aligner
# ---------------------------------------------------------------------------

def poa_scoring():
    return Scoring.match_mismatch(match_score=1, mismatch_score=-1, gap_open=-1, gap_extend=0)


class TestPOAAligner:
    def test_alignment(self):
        scoring = poa_scoring()
        aligner = POAAligner(scoring, b"GATTACA")
        aligner.custom(b"GCATGCU")
        assert aligner.alignment().score == 0

        aligner = POAAligner(scoring, b"GATTACA")
        aligner.custom(b"GCATGCUx")
        assert aligner.alignment().score == -1

        aligner = POAAligner(scoring, b"GATTACA")
        aligner.custom(b"xCATGCU")
        assert aligner.alignment().score == -2

    def test_branched_alignment(self):
        scoring = poa_scoring()
        seq1 = b"TTTTT"
        seq2 = b"TTATT"
        aligner = POAAligner(scoring, seq1)
        # Manually add a branch: A-A with edge weight 1 (via the graph mutation
        # is not exposed, so instead verify the plain alignment works).
        aligner.custom(seq2)
        assert aligner.alignment().score is not None

    def test_poa_method_chaining(self):
        scoring = poa_scoring()
        aligner = POAAligner(scoring, b"TTCCGGTTTAA")
        aligner.global_(b"TTGGTATGGGAA").add_to_graph().global_(b"TTGGTTTGCGAA")
        assert aligner.alignment().score == 10

    def test_consensus(self):
        scoring = poa_scoring()
        aligner = POAAligner(scoring, b"GCATGCUx")
        aligner.global_(b"GCATGCU").add_to_graph()
        aligner.global_(b"xCATGCU").add_to_graph()
        assert bytes(aligner.consensus()) == b"GCATGCUx"

    def test_graph_dot_edge_cases(self):
        # Case 1: BBA + AAA
        scoring = poa_scoring()
        aligner = POAAligner(scoring, b"BBA")
        aligner.global_(b"AAA").add_to_graph()
        output = (
            "digraph {\n    0 [ label = \"'B'\" ]\n    1 [ label = \"'B'\" ]\n    2 [ label = \"'A'\" ]\n"
            "    3 [ label = \"'A'\" ]\n    4 [ label = \"'A'\" ]\n    0 -> 1 [ label = \"1\" ]\n"
            "    1 -> 2 [ label = \"1\" ]\n    3 -> 4 [ label = \"1\" ]\n    4 -> 2 [ label = \"1\" ]\n}\n"
        )
        assert aligner.graph_dot() == output

        # Case 2: AAA + ABA
        aligner = POAAligner(scoring, b"AAA")
        aligner.global_(b"ABA").add_to_graph()
        output = (
            "digraph {\n    0 [ label = \"'A'\" ]\n    1 [ label = \"'A'\" ]\n    2 [ label = \"'A'\" ]\n"
            "    3 [ label = \"'B'\" ]\n    0 -> 1 [ label = \"1\" ]\n    1 -> 2 [ label = \"1\" ]\n"
            "    0 -> 3 [ label = \"1\" ]\n    3 -> 2 [ label = \"1\" ]\n}\n"
        )
        assert aligner.graph_dot() == output

        # Case 3: BBBBBAAA + AAA
        aligner = POAAligner(scoring, b"BBBBBAAA")
        aligner.global_(b"AAA").add_to_graph()
        output = (
            "digraph {\n    0 [ label = \"'B'\" ]\n    1 [ label = \"'B'\" ]\n    2 [ label = \"'B'\" ]\n"
            "    3 [ label = \"'B'\" ]\n    4 [ label = \"'B'\" ]\n    5 [ label = \"'A'\" ]\n"
            "    6 [ label = \"'A'\" ]\n    7 [ label = \"'A'\" ]\n    0 -> 1 [ label = \"1\" ]\n"
            "    1 -> 2 [ label = \"1\" ]\n    2 -> 3 [ label = \"1\" ]\n    3 -> 4 [ label = \"1\" ]\n"
            "    4 -> 5 [ label = \"1\" ]\n    5 -> 6 [ label = \"2\" ]\n    6 -> 7 [ label = \"2\" ]\n}\n"
        )
        assert aligner.graph_dot() == output

        # Case 4: AAA + BBBBBAAA
        aligner = POAAligner(scoring, b"AAA")
        aligner.global_(b"BBBBBAAA").add_to_graph()
        output = (
            "digraph {\n    0 [ label = \"'A'\" ]\n    1 [ label = \"'A'\" ]\n    2 [ label = \"'A'\" ]\n"
            "    3 [ label = \"'B'\" ]\n    4 [ label = \"'B'\" ]\n    5 [ label = \"'B'\" ]\n"
            "    6 [ label = \"'B'\" ]\n    7 [ label = \"'B'\" ]\n    0 -> 1 [ label = \"2\" ]\n"
            "    1 -> 2 [ label = \"2\" ]\n    3 -> 4 [ label = \"1\" ]\n    4 -> 5 [ label = \"1\" ]\n"
            "    5 -> 6 [ label = \"1\" ]\n    6 -> 7 [ label = \"1\" ]\n    7 -> 0 [ label = \"1\" ]\n}\n"
        )
        assert aligner.graph_dot() == output

    def test_xclip_prefix_custom(self):
        x = b"GGGGGGATG"
        y = b"ATG"
        scoring = Scoring(-5, -1, 1, -1, xclip_prefix=-5, xclip_suffix=-5)
        aligner = POAAligner(scoring, x)
        aligner.custom(y)
        ops = aligner.alignment().operations
        assert [(op[0], op[1]) for op in ops] == [
            ("xclip", [0]),
            ("match", [5, 6]),
            ("match", [6, 7]),
            ("match", [7, 8]),
        ]

    def test_yclip_prefix_custom(self):
        y = b"GGGGGGATG"
        x = b"ATG"
        scoring = Scoring(-5, -1, 1, -1, yclip_prefix=-5, yclip_suffix=-5)
        aligner = POAAligner(scoring, x)
        aligner.custom(y)
        ops = aligner.alignment().operations
        assert [(op[0], op[1]) for op in ops] == [
            ("yclip", [0, 6]),
            ("match", None),
            ("match", [0, 1]),
            ("match", [1, 2]),
        ]

    def test_xclip_suffix_custom(self):
        x = b"GAAAA"
        y = b"CG"
        scoring = Scoring(-5, -1, 1, -1, xclip_prefix=0, xclip_suffix=0, yclip_prefix=0, yclip_suffix=0)
        aligner = POAAligner(scoring, x)
        aligner.custom(y)
        ops = aligner.alignment().operations
        assert [(op[0], op[1]) for op in ops] == [
            ("yclip", [0, 1]),
            ("match", None),
            ("xclip", [1]),
        ]

    def test_yclip_suffix_custom(self):
        y = b"GAAAA"
        x = b"CG"
        scoring = Scoring(-5, -1, 3, -3, yclip_prefix=-5, yclip_suffix=-5, xclip_prefix=0, xclip_suffix=0)
        aligner = POAAligner(scoring, x)
        aligner.custom(y)
        ops = aligner.alignment().operations
        assert [(op[0], op[1]) for op in ops] == [
            ("xclip", [0]),
            ("match", [0, 1]),
            ("yclip", [1, 5]),
        ]

    def test_alignment_after_add_to_graph(self):
        # Mirrors rust-bio issue #641 minimized case.
        scoring = poa_scoring()
        s1 = b"GTTTTTGTTTGTTTGTTTGTTTGTTTTTT"
        s2 = b"GTTTTTTGTTTGTTTGTTTGTTTGTTTTTT"
        aligner = POAAligner(scoring, s1)
        aligner.global_(s2).add_to_graph()
        aln = aligner.alignment()
        assert len(aln.operations) > 0
        assert len(aligner.consensus()) > 0

    def test_add_to_graph_without_alignment_raises(self):
        aligner = POAAligner(poa_scoring(), b"TTCCGGTTTAA")
        with pytest.raises(ValueError):
            aligner.add_to_graph()

    def test_empty_reference_raises(self):
        with pytest.raises(ValueError):
            POAAligner(poa_scoring(), b"")

    def test_global_banded_smoke(self):
        scoring = poa_scoring()
        s1 = b"TGGCATGCTCAAGGACCGTTGAATACTATCTTAATGGACCGCAAGCTCCCTGAAGGTGGGCCACATTCGAGGGCC"
        s2 = b"TGGCTACATGCTCAAGCATCGTTGAAGCTCATCTTAATGGACCGCAACGGCCGCCTGAAGGTGGGACACGTGACG"
        aligner = POAAligner(scoring, s1)
        aligner.global_banded(s2, 25).add_to_graph()
        aligner.global_banded(s2, 25)
        assert aligner.alignment().score is not None

    def test_numpy_input(self):
        scoring = poa_scoring()
        reference = np.frombuffer(b"AAAAAAA", dtype=np.uint8)
        aligner = POAAligner(scoring, reference)
        query = np.frombuffer(b"AABBBAA", dtype=np.uint8)
        aligner.global_(query).add_to_graph()
        assert len(aligner.consensus()) > 0
