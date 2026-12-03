"""Tests for GC content (mirrors Rust tests in rust-bio's ``seq_analysis/gc.rs``)."""

import numpy as np
import pytest

from roquefort import gc_content, gc3_content


def test_gc_content():
    assert gc_content(b"ATAT") == 0.0
    assert gc_content(b"ATGC") == 0.5
    assert gc_content(b"GCGC") == 1.0


def test_gc_content_numpy():
    assert gc_content(np.array(list(b"ATGC"), dtype=np.uint8)) == 0.5


def test_gc3_content():
    seq = b"AAGTAGTAA"
    assert gc3_content(seq) == pytest.approx(2.0 / 3.0)
    assert gc3_content(b"GAA") == 0.0
    assert gc3_content(b"") == 0.0


def test_gc3_content_numpy():
    assert gc3_content(np.array(list(b"AAGTAGTAA"), dtype=np.uint8)) == pytest.approx(2.0 / 3.0)
