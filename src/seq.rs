// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Sequence arguments with `str`/`bytes` echo support.
//!
//! Every sequence argument accepted by the wrapper goes through [`Seq::from_py`]:
//!
//! - A `str` argument is validated to be ASCII up front (else `ValueError`)
//!   and is stored with [`Echo::Str`].
//! - Anything else (`bytes`, `bytearray`, `memoryview`, NumPy `uint8` arrays,
//!   `array.array`, ...) goes through the existing buffer-protocol path and
//!   is stored with [`Echo::Bytes`].
//!
//! Sequences derived from a user-supplied argument are echoed back with the
//! same kind: `Echo::Str` → `str`, `Echo::Bytes` → `bytes`. Because `str`
//! inputs are ASCII-validated up front, ASCII output is guaranteed to be
//! valid UTF-8, so echoing cannot fail.
//!
//! `str` must be checked before the buffer fallback: `str` supports the
//! buffer protocol.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};

use crate::errors::err;

/// The echo kind of a sequence derived from a user-supplied argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Echo {
    /// The argument was a `str`; the result is a `str`.
    Str,
    /// The argument was any other buffer-protocol object; the result is `bytes`.
    Bytes,
}

/// A sequence (owned bytes) plus the echo kind to use when returning it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seq {
    pub bytes: Vec<u8>,
    pub echo: Echo,
}

impl Seq {
    /// Extract a sequence from a Python object.
    ///
    /// `str` arguments are validated as ASCII and stored with [`Echo::Str`];
    /// everything else goes through the buffer-protocol path and is stored
    /// with [`Echo::Bytes`].
    pub fn from_py<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<Seq> {
        // str must be checked before the buffer fallback: str supports the
        // buffer protocol.
        if obj.is_instance_of::<PyString>() {
            let s = obj.extract::<&str>()?;
            if !s.is_ascii() {
                return err("sequence must be ASCII");
            }
            return Ok(Seq {
                bytes: s.as_bytes().to_vec(),
                echo: Echo::Str,
            });
        }
        let buf = PyBuffer::get(obj).map_err(|_| {
            PyErr::new::<PyTypeError, _>(
                "sequence must be a buffer-protocol object (bytes, bytearray, memoryview, NumPy array, ...) or a str",
            )
        })?;
        let slice = buf.as_slice(py).ok_or_else(|| {
            PyErr::new::<PyTypeError, _>("buffer must be C-contiguous")
        })?;
        let mut bytes = Vec::with_capacity(slice.len());
        for cell in slice {
            bytes.push(cell.get());
        }
        Ok(Seq {
            bytes,
            echo: Echo::Bytes,
        })
    }

    /// Convert the sequence back to a Python object (`str` or `bytes`).
    pub fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.echo {
            Echo::Str => {
                let s = String::from_utf8(self.bytes.clone()).map_err(|_| {
                    PyErr::new::<PyValueError, _>("sequence is not valid UTF-8")
                })?;
                Ok(PyString::new(py, &s).into_any())
            }
            Echo::Bytes => Ok(PyBytes::new(py, &self.bytes).into_any()),
        }
    }
}

impl<'py> FromPyObject<'py> for Seq {
    fn extract_bound(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        Seq::from_py(obj.py(), obj)
    }
}
