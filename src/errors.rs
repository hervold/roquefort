// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Error helpers.
//!
//! Built-in exceptions are raised rather than a custom exception hierarchy:
//! with the `abi3` feature enabled, pyo3 does not support subclassing native
//! exception types. Users can catch `ValueError` (or `TypeError`) for all
//! invalid-input conditions.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Raise a `ValueError` with the given message.
pub fn err<T>(message: impl Into<String>) -> PyResult<T> {
    Err(PyErr::new::<PyValueError, _>(message.into()))
}
