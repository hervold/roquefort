"""Tests for discrete-emission HMM (mirrors Rust tests in rust-bio's ``stats/hmm/mod.rs``)."""

import math

import numpy as np
import pytest

from roquefort import HMM


def toy_hmm():
    # Toy example from Borodovsky & Ekisheva (2006), pp. 80.
    # States: 0=High GC content, 1=Low GC content
    # Symbols: 0=A, 1=C, 2=G, 3=T
    transition = [[0.5, 0.5], [0.4, 0.6]]
    observation = [[0.2, 0.3, 0.3, 0.2], [0.3, 0.2, 0.2, 0.3]]
    initial = [0.5, 0.5]
    return HMM(transition, observation, initial)


def test_discrete_viterbi_toy_example():
    hmm = toy_hmm()
    path, log_prob = hmm.viterbi([2, 2, 1, 0, 1, 3, 2, 0, 0])
    assert path == [0, 0, 0, 1, 1, 1, 1, 1, 1]
    assert math.exp(log_prob) == pytest.approx(4.25e-8, abs=1e-9)


def test_discrete_forward_toy_example():
    hmm = toy_hmm()
    _, log_prob = hmm.forward([2, 2, 1, 0])
    assert math.exp(log_prob) == pytest.approx(0.0038432, abs=0.0001)


def test_discrete_backward_toy_example():
    hmm = toy_hmm()
    _, log_prob = hmm.backward([2, 2, 1, 0])
    assert math.exp(log_prob) == pytest.approx(0.0038432, abs=0.0001)


def test_discrete_forward_equals_backward_toy_example():
    hmm = toy_hmm()
    for len_ in range(1, 10):
        seq = [(i * 7 + 3) % 4 for i in range(len_)]
        fwd = math.exp(hmm.forward(seq)[1])
        bck = math.exp(hmm.backward(seq)[1])
        assert fwd == pytest.approx(bck, abs=0.00001)


def test_baum_welch_toy_example():
    hmm = toy_hmm()
    pi, transitions, observations_hat, end = hmm.baum_welch([2, 2, 1, 0])
    assert isinstance(pi, np.ndarray)
    assert isinstance(transitions, np.ndarray)
    assert isinstance(observations_hat, np.ndarray)
    assert isinstance(end, np.ndarray)
    # initial probs must be valid
    assert pi.sum() == pytest.approx(1.0, abs=1e-4)
    # transition rows must be valid
    for row in transitions:
        assert row.sum() == pytest.approx(1.0, abs=1e-4)
    # observation rows must be valid (one column per distinct observation in the sequence)
    for row in observations_hat:
        assert row.sum() == pytest.approx(1.0, abs=1e-4)
    # end probs are 1.0 for this non-opt-end model
    assert np.allclose(end, [1.0, 1.0])


def test_forward_backward_return_numpy_arrays():
    hmm = toy_hmm()
    table, log_prob = hmm.forward([2, 2, 1, 0])
    assert isinstance(table, np.ndarray)
    assert table.shape == (4, 2)
    assert table.dtype == np.float64
    assert isinstance(log_prob, float)
    table, log_prob = hmm.backward([2, 2, 1, 0])
    assert isinstance(table, np.ndarray)
    assert table.shape == (4, 2)


def test_viterbi_numpy_observations():
    hmm = toy_hmm()
    obs = np.array([2, 2, 1, 0], dtype=np.int64)
    path, _ = hmm.viterbi(obs)
    assert path == [0, 0, 0, 1]


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        HMM([[0.5, 0.5]], [[0.5, 0.5], [0.5, 0.5]], [0.5, 0.5])
    with pytest.raises(ValueError):
        HMM([[0.5, 0.5]], [[0.5, 0.5]], [0.5])


def test_observation_out_of_range():
    hmm = toy_hmm()
    with pytest.raises(ValueError):
        hmm.viterbi([0, 99])


def test_observation_wrong_type():
    hmm = toy_hmm()
    with pytest.raises(TypeError):
        hmm.viterbi(["not-an-int"])
