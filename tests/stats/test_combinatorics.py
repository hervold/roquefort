"""Tests for combinatorics (mirrors Rust tests in rust-bio's ``stats/combinatorics.rs``)."""

import pytest

from roquefort import combinations, combinations_with_repl, scaled_combinations


def test_comb():
    assert combinations(10, 3) == 120.0
    assert combinations(100, 2) == 4950.0


def test_comb_with_repl():
    assert combinations_with_repl(10, 3) == 220.0
    assert combinations_with_repl(100, 2) == 5050.0


def test_comb_scaled():
    # scale by 1e-5 to avoid overflow for large n
    assert scaled_combinations(150, 80, 1e-5) == pytest.approx(6.6643938163479384e+38)


def test_comb_with_repl_edge_cases():
    assert combinations_with_repl(0, 0) == 1.0
    assert combinations_with_repl(0, 5) == 0.0


def test_comb_k_exceeds_n():
    # rust-bio returns 0.0 when k > n (no error)
    assert combinations(3, 5) == 0.0
