"""Tests for Bayesian statistics (mirrors Rust tests in rust-bio's ``stats/bayesian/``)."""

import numpy as np
import pytest

from roquefort import BayesFactor, expected_fdr


def test_expected_fdr():
    # mirrors test_expected_fdr in stats/bayesian/mod.rs
    peps = [0.1, 0.0, 0.25]
    fdrs = expected_fdr(peps)
    assert isinstance(fdrs, np.ndarray)
    assert fdrs.dtype == np.float64
    assert fdrs.shape == (3,)
    # FDR is monotonically non-decreasing in the PEP threshold
    assert fdrs[0] == pytest.approx(0.05, abs=1e-9)
    assert fdrs[1] == pytest.approx(0.0, abs=1e-9)
    assert fdrs[2] == pytest.approx(0.35 / 3.0, abs=1e-6)


def test_expected_fdr_invalid_input():
    with pytest.raises(ValueError):
        expected_fdr([-0.1])
    with pytest.raises(ValueError):
        expected_fdr([1.5])
    with pytest.raises(ValueError):
        expected_fdr([float("nan")])


def test_bayes_factor():
    # mirrors test_bayes_factor in stats/bayesian/bayes_factors.rs
    bf = BayesFactor(0.5, 0.1)
    assert bf.value == pytest.approx(5.0, abs=1e-9)
    assert bf.evidence_kass_raftery() == "positive"


def test_bayes_factor_nan():
    # mirrors test_bayes_factor_nan
    bf = BayesFactor(float("nan"), 0.1)
    assert bf.evidence_kass_raftery() == "none"


def test_bayes_factor_invalid_input():
    with pytest.raises(ValueError):
        BayesFactor(-0.1, 0.5)
    with pytest.raises(ValueError):
        BayesFactor(0.5, 0.0)
