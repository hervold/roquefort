// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Amino-acid substitution matrices: BLOSUM and PAM.
//!
//! Backed by `bio::scores`. All functions take two single-letter amino-acid
//! codes (or one-character bytes/strings) and return the substitution score.
//!
//! Ambiguous symbols: ``Y`` (23), ``Z`` (24), ``X`` (25) and ``*`` (26) are
//! supported; ``*`` is the stop codon / termination symbol.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// Extract a single amino-acid symbol (ASCII byte) from a Python object.
fn symbol<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<u8> {
    if let Ok(b) = obj.extract::<&[u8]>() {
        if b.len() != 1 {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "{} must be a single-character string/bytes, got {} characters",
                name,
                b.len()
            )));
        }
        return Ok(b[0]);
    }
    if let Ok(s) = obj.extract::<String>() {
        let b = s.as_bytes();
        if b.len() != 1 {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "{} must be a single-character string, got {} characters",
                name,
                b.len()
            )));
        }
        return Ok(b[0]);
    }
    if let Ok(i) = obj.extract::<u8>() {
        return Ok(i);
    }
    Err(PyErr::new::<PyTypeError, _>(format!(
        "{} must be a single-character string/bytes or a byte value",
        name
    )))
}

fn score<F>(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, table: &str, f: F) -> PyResult<i32>
where
    F: FnOnce(u8, u8) -> i32,
{
    let a = symbol(a, "a")?;
    let b = symbol(b, "b")?;
    // Reject symbols outside the table's alphabet (A-Z plus *) rather than
    // panicking on the lookup's arithmetic.
    let valid = |c: u8| -> bool {
        (b'A'..=b'Z').contains(&c) || c == b'*'
    };
    if !valid(a) || !valid(b) {
        return Err(PyErr::new::<PyValueError, _>(format!(
            "{}: symbols must be single-letter amino-acid codes (A-Z) or '*'",
            table
        )));
    }
    Ok(f(a, b))
}

/// BLOSUM62 substitution score.
#[pyfunction]
pub fn blosum62<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "blosum62", bio::scores::blosum62)
}

/// BLOSUM45 substitution score.
#[pyfunction]
pub fn blosum45<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "blosum45", bio::scores::blosum45)
}

/// BLOSUM30 substitution score.
#[pyfunction]
pub fn blosum30<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "blosum30", bio::scores::blosum30)
}

/// PAM40 substitution score.
#[pyfunction]
pub fn pam40<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "pam40", bio::scores::pam40)
}

/// PAM120 substitution score.
#[pyfunction]
pub fn pam120<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "pam120", bio::scores::pam120)
}

/// PAM200 substitution score.
#[pyfunction]
pub fn pam200<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "pam200", bio::scores::pam200)
}

/// PAM250 substitution score.
#[pyfunction]
pub fn pam250<'py>(a: &Bound<'py, PyAny>, b: &Bound<'py, PyAny>) -> PyResult<i32> {
    score(a, b, "pam250", bio::scores::pam250)
}
