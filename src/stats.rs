// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Statistics: discrete-emission HMMs, combinatorics, Bayesian helpers.
//!
//! Backed by `bio::stats`.

use ndarray::{Array1, Array2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use bio::stats::bayesian::{expected_fdr as expected_fdr_inner, BayesFactor as BayesFactorInner};
use bio::stats::combinatorics::{
    combinations as combinations_inner, combinations_with_repl as combinations_with_repl_inner,
    scaled_combinations as scaled_combinations_inner,
};
use bio::stats::hmm::discrete_emission::Model as DiscreteEmissionModel;
use bio::stats::hmm::{backward as backward_inner, baum_welch as baum_welch_inner, forward as forward_inner, viterbi as viterbi_inner};
use bio::stats::LogProb;

/// Build a 1-D ``float64`` NumPy array from a slice of ``f64``.
///
/// NumPy is imported lazily so the rest of the module does not depend on it
/// at import time.
fn numpy_array_1d<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let arr = numpy.getattr("array")?.call1((values.to_vec(),))?;
    Ok(arr)
}

/// Build a 2-D ``float64`` NumPy array (shape ``(rows, cols)``) from rows.
fn numpy_array_2d<'py>(py: Python<'py>, rows: &[Vec<f64>]) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let arr = numpy.getattr("array")?.call1((rows.to_vec(),))?;
    Ok(arr)
}

// ---------------------------------------------------------------------------
// Combinatorics
// ---------------------------------------------------------------------------

/// Return ``n! / (k! (n-k)!)``.
///
/// Arguments
/// ---------
/// n : int
///     Number of items.
/// k : int
///     Number of items to choose.
#[pyfunction]
pub fn combinations(n: u64, k: u64) -> f64 {
    combinations_inner(n, k)
}

/// Return ``(n + k - 1)! / (k! (n - 1)!)`` — combinations with replacement.
///
/// Arguments
/// ---------
/// n : int
///     Number of items.
/// k : int
///     Number of items to choose.
#[pyfunction]
pub fn combinations_with_repl(n: u64, k: u64) -> f64 {
    combinations_with_repl_inner(n, k)
}

/// Return ``n! / (k! (n-k)!) * scale``.
///
/// Arguments
/// ---------
/// n : int
///     Number of items.
/// k : int
///     Number of items to choose.
/// scale : float
///     Scaling factor applied to the result.
#[pyfunction]
pub fn scaled_combinations(n: u64, k: u64, scale: f64) -> f64 {
    scaled_combinations_inner(n, k, scale)
}

// ---------------------------------------------------------------------------
// Bayesian helpers
// ---------------------------------------------------------------------------

/// Expected false-discovery rate for a set of posterior error probabilities
/// (PEPs), following Müller, Parmigiani & Rice (2006).
///
/// Arguments
/// ---------
/// peps : list[float]
///     Posterior error probabilities, in ``[0, 1]``.
///
/// Returns
/// -------
/// numpy.ndarray
///     Expected FDR for each PEP, in the same order, as linear probabilities
///     in ``[0, 1]`` (float64, shape ``(n,)``).
#[pyfunction]
pub fn expected_fdr<'py>(py: Python<'py>, peps: Vec<f64>) -> PyResult<Bound<'py, PyAny>> {
    let mut peps_ln = Vec::with_capacity(peps.len());
    for &p in &peps {
        if !(0.0..=1.0).contains(&p) || p.is_nan() {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "posterior error probabilities must be in [0, 1]: {}",
                p
            )));
        }
        peps_ln.push(LogProb::from(bio::stats::Prob(p)));
    }
    let fdrs = expected_fdr_inner(&peps_ln);
    let values: Vec<f64> = fdrs.iter().map(|l| l.exp()).collect();
    numpy_array_1d(py, &values)
}

/// A Bayes factor between two pieces of evidence.
///
/// ``BayesFactor(a, b) = a / b`` where ``a`` and ``b`` are the probabilities
/// of the two pieces of evidence (on the linear scale).
#[pyclass(name = "BayesFactor", module = "roquefort")]
#[derive(Clone, Copy)]
pub struct BayesFactor {
    inner: BayesFactorInner,
}

#[pymethods]
impl BayesFactor {
    #[new]
    #[pyo3(signature = (a, b))]
    fn new(a: f64, b: f64) -> PyResult<Self> {
        // NaN is allowed (mirrors rust-bio's tuple-struct construction);
        // `evidence_kass_raftery` reports "none" for it.
        if !a.is_nan() && !(0.0..=1.0).contains(&a) {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "a must be in [0, 1]: {}",
                a
            )));
        }
        if !b.is_nan() && !(0.0..=1.0).contains(&b) {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "b must be in [0, 1]: {}",
                b
            )));
        }
        if b <= 0.0 {
            return Err(PyErr::new::<PyValueError, _>(
                "b must be > 0 to compute a Bayes factor",
            ));
        }
        Ok(BayesFactor {
            inner: BayesFactorInner::new(
                LogProb::from(bio::stats::Prob(a)),
                LogProb::from(bio::stats::Prob(b)),
            ),
        })
    }

    /// The factor itself (linear scale).
    #[getter]
    fn value(&self) -> f64 {
        *self.inner
    }

    /// Strength of evidence as defined by Kass & Raftery (1995):
    /// ``"none"``, ``"barely"``, ``"positive"``, ``"strong"`` or
    /// ``"very-strong"``.
    fn evidence_kass_raftery(&self) -> &'static str {
        use bio::stats::bayesian::bayes_factors::evidence::KassRaftery;
        match self.inner.evidence_kass_raftery() {
            KassRaftery::None => "none",
            KassRaftery::Barely => "barely",
            KassRaftery::Positive => "positive",
            KassRaftery::Strong => "strong",
            KassRaftery::VeryStrong => "very-strong",
        }
    }

    fn __repr__(&self) -> String {
        format!("BayesFactor({:.6})", *self.inner)
    }
}

// ---------------------------------------------------------------------------
// HMM
// ---------------------------------------------------------------------------

/// A discrete-emission Hidden Markov Model.
///
/// Construct with the transition matrix (``NxN``), observation probability
/// matrix (``NxM``) and initial state distribution (length ``N``), all as
/// probability values (not log-probabilities).
///
/// Arguments
/// ---------
/// transition : array-like
///     ``N x N`` transition probabilities.
/// observation : array-like
///     ``N x M`` observation probabilities.
/// initial : array-like
///     ``N`` initial state probabilities.
#[pyclass(name = "HMM", module = "roquefort")]
pub struct HMM {
    inner: DiscreteEmissionModel,
    num_states: usize,
    num_observations: usize,
}

fn to_array2(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Array2<f64>> {
    let obj = obj.extract::<Vec<Vec<f64>>>().map_err(|_| {
        PyErr::new::<PyTypeError, _>(format!(
            "{} must be a sequence of sequences of floats (e.g. list of lists)",
            name
        ))
    })?;
    if obj.is_empty() || obj[0].is_empty() {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "{} must not be empty",
            name
        )));
    }
    let cols = obj[0].len();
    for row in &obj {
        if row.len() != cols {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "{} must be rectangular",
                name
            )));
        }
    }
    let rows = obj.len();
    let flat: Vec<f64> = obj.into_iter().flatten().collect();
    Array2::from_shape_vec((rows, cols), flat)
        .map_err(|e| PyErr::new::<PyValueError, _>(format!("{}: {}", name, e)))
}

fn to_array1(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Array1<f64>> {
    let obj = obj.extract::<Vec<f64>>().map_err(|_| {
        PyErr::new::<PyTypeError, _>(format!(
            "{} must be a sequence of floats (e.g. list of floats)",
            name
        ))
    })?;
    if obj.is_empty() {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "{} must not be empty",
            name
        )));
    }
    Ok(Array1::from(obj))
}

#[pymethods]
impl HMM {
    #[new]
    #[pyo3(signature = (transition, observation, initial))]
    fn new(transition: &Bound<'_, PyAny>, observation: &Bound<'_, PyAny>, initial: &Bound<'_, PyAny>) -> PyResult<Self> {
        let transition = to_array2(transition, "transition")?;
        let observation = to_array2(observation, "observation")?;
        let initial = to_array1(initial, "initial")?;

        let (an0, an1) = transition.dim();
        let (bn, bm) = observation.dim();
        let pin = initial.dim();
        if an0 != an1 || an0 != bn || an0 != pin {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "inconsistent dimensions: transition is {}x{}, observation is {}x{}, initial is {}",
                an0, an1, bn, bm, pin
            )));
        }

        let inner = DiscreteEmissionModel::with_float(&transition, &observation, &initial)
            .map_err(|e| PyErr::new::<PyValueError, _>(format!("invalid model: {}", e)))?;

        Ok(HMM {
            inner,
            num_states: an0,
            num_observations: bm,
        })
    }

    /// Number of states in the model.
    #[getter]
    fn num_states(&self) -> usize {
        self.num_states
    }

    /// Number of observation symbols in the model.
    #[getter]
    fn num_observations(&self) -> usize {
        self.num_observations
    }

    /// Viterbi algorithm.
    ///
    /// Arguments
    /// ---------
    /// observations : list[int]
    ///     Observation indices, in ``[0, num_observations)``.
    ///
    /// Returns
    /// -------
    /// tuple[list[int], float]
    ///     The most likely state path and the log-probability of the
    ///     observations under the model.
    fn viterbi(&self, observations: Vec<usize>) -> PyResult<(Vec<usize>, f64)> {
        check_observations(&observations, self.num_observations)?;
        let (path, log_prob) = viterbi_inner(&self.inner, &observations);
        Ok((path.iter().map(|s| s.0).collect(), *log_prob))
    }

    /// Forward algorithm.
    ///
    /// Arguments
    /// ---------
    /// observations : list[int]
    ///     Observation indices, in ``[0, num_observations)``.
    ///
    /// Returns
    /// -------
    /// tuple[numpy.ndarray, float]
    ///     The forward probability matrix (linear scale, ``time x state``)
    ///     and the log-probability of the observations.
    fn forward<'py>(&self, py: Python<'py>, observations: Vec<usize>) -> PyResult<(Bound<'py, PyAny>, f64)> {
        check_observations(&observations, self.num_observations)?;
        let (table, log_prob) = forward_inner(&self.inner, &observations);
        Ok((numpy_array_2d(py, &array2_to_vec(&table))?, *log_prob))
    }

    /// Backward algorithm.
    ///
    /// Arguments
    /// ---------
    /// observations : list[int]
    ///     Observation indices, in ``[0, num_observations)``.
    ///
    /// Returns
    /// -------
    /// tuple[numpy.ndarray, float]
    ///     The backward probability matrix (linear scale, ``time x state``)
    ///     and the log-probability of the observations.
    fn backward<'py>(&self, py: Python<'py>, observations: Vec<usize>) -> PyResult<(Bound<'py, PyAny>, f64)> {
        check_observations(&observations, self.num_observations)?;
        let (table, log_prob) = backward_inner(&self.inner, &observations);
        Ok((numpy_array_2d(py, &array2_to_vec(&table))?, *log_prob))
    }

    /// One step of the Baum-Welch algorithm.
    ///
    /// Arguments
    /// ---------
    /// observations : list[int]
    ///     Observation indices, in ``[0, num_observations)``.
    ///
    /// Returns
    /// -------
    /// tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
    ///     ``(initial, transitions, observations_hat, end)`` — the estimated
    ///     initial state distribution, transition matrix, observation matrix
    ///     and end probabilities, all on the linear (probability) scale.
    fn baum_welch<'py>(&self, py: Python<'py>, observations: Vec<usize>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        check_observations(&observations, self.num_observations)?;
        let (pi_hat, transitions_hat, observations_hat, end_hat) =
            baum_welch_inner(&self.inner, &observations);
        Ok((
            numpy_array_1d(py, &array1_to_vec(&pi_hat))?,
            numpy_array_2d(py, &array2_to_vec(&transitions_hat))?,
            numpy_array_2d(py, &array2_to_vec(&observations_hat))?,
            numpy_array_1d(py, &array1_to_vec(&end_hat))?,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "HMM(num_states={}, num_observations={})",
            self.num_states, self.num_observations
        )
    }
}

fn check_observations(observations: &[usize], num_observations: usize) -> PyResult<()> {
    if observations.is_empty() {
        return Err(PyErr::new::<PyValueError, _>(
            "observations must not be empty",
        ));
    }
    for &o in observations {
        if o >= num_observations {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "observation index {} out of range [0, {})",
                o, num_observations
            )));
        }
    }
    Ok(())
}

fn array1_to_vec(arr: &Array1<LogProb>) -> Vec<f64> {
    arr.iter().map(|p| p.exp()).collect()
}

fn array2_to_vec(arr: &Array2<LogProb>) -> Vec<Vec<f64>> {
    arr.rows().into_iter().map(|r| r.iter().map(|p| p.exp()).collect()).collect()
}
