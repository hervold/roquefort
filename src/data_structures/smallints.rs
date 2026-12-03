// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `SmallInts` data structure.
//!
//! Small ints (u8) are stored inline; big ints (usize) are stored separately
//! in a BTree. Values below 255 are stored inline, values >= 255 are stored
//! as big ints.

use pyo3::prelude::*;

use crate::errors::err;

/// A sequence of small integers with a few big integers.
///
/// Concretized to `SmallInts<u8, usize>` (small ints are `u8`, big ints are
/// `usize`). `get`/`set`/`push` take and return plain Python ints.
#[pyclass(name = "SmallInts", module = "roquefort")]
pub struct SmallInts {
    inner: bio::data_structures::smallints::SmallInts<u8, usize>,
}

#[pymethods]
impl SmallInts {
    /// Create a new, empty instance.
    #[new]
    fn new() -> Self {
        SmallInts {
            inner: Default::default(),
        }
    }

    /// Create a new instance with the given capacity.
    #[staticmethod]
    fn with_capacity(n: usize) -> Self {
        SmallInts {
            inner: bio::data_structures::smallints::SmallInts::with_capacity(n),
        }
    }

    /// Create a new instance containing `n` times the integer `v`.
    ///
    /// `v` must be in `0..255` (values >= 255 would be stored as big ints,
    /// which the Rust constructor does not support).
    #[staticmethod]
    fn from_elem(v: u8, n: usize) -> PyResult<Self> {
        if v >= 255 {
            return err("v must be smaller than 255");
        }
        Ok(SmallInts {
            inner: bio::data_structures::smallints::SmallInts::from_elem(v, n),
        })
    }

    /// Return the integer at position `i`, or `None` if `i` is out of range.
    fn get(&self, i: usize) -> Option<usize> {
        self.inner.get(i)
    }

    /// Append `v` to the sequence.
    fn push(&mut self, v: usize) {
        self.inner.push(v);
    }

    /// Set the value of position `i` to `v`.
    fn set(&mut self, i: usize, v: usize) -> PyResult<()> {
        if i >= self.inner.len() {
            return err(format!("index out of range ({} >= {})", i, self.inner.len()));
        }
        self.inner.set(i, v);
        Ok(())
    }

    /// Iterate over the sequence (eager list).
    fn iter(&self) -> Vec<usize> {
        self.inner.iter().collect()
    }

    /// Decompress into a normal vector of big integers.
    fn decompress(&self) -> Vec<usize> {
        self.inner.decompress()
    }

    /// Length of the sequence.
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// Is the sequence empty?
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __eq__(&self, other: &SmallInts) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!("SmallInts({:?})", self.inner.decompress())
    }
}
