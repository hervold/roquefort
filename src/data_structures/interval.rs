// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! A shared half-open interval type used by the data structure wrappers.

use pyo3::prelude::*;

use crate::errors::err;

/// A half-open interval `[start, end)`.
#[pyclass(name = "Interval", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interval {
    pub start: i64,
    pub end: i64,
}

#[pymethods]
impl Interval {
    /// Create a new interval. `end` must be >= `start`.
    #[new]
    #[pyo3(signature = (start, end))]
    fn new(start: i64, end: i64) -> PyResult<Self> {
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        Ok(Interval { start, end })
    }

    /// The start position (inclusive).
    #[getter]
    fn start(&self) -> i64 {
        self.start
    }

    /// The end position (exclusive).
    #[getter]
    fn end(&self) -> i64 {
        self.end
    }

    /// The width of the interval.
    fn __len__(&self) -> usize {
        (self.end - self.start) as usize
    }

    /// Resolve the suffix array positions covered by this interval.
    ///
    /// `sa` is the suffix array (a list of positions). Returns the positions
    /// `sa[i]` for `i` in `[start, end)`. Raises `ValueError` if the interval
    /// is out of range of `sa`.
    fn occ(&self, sa: Vec<usize>) -> PyResult<Vec<usize>> {
        if self.start < 0 || self.end < 0 || self.end as usize > sa.len() || self.start as usize > self.end as usize {
            return err(format!(
                "interval [{}, {}) out of range of suffix array of length {}",
                self.start,
                self.end,
                sa.len()
            ));
        }
        Ok(sa[self.start as usize..self.end as usize].to_vec())
    }

    fn __eq__(&self, other: &Interval) -> bool {
        self.start == other.start && self.end == other.end
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.start.hash(&mut h);
        self.end.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("Interval({}..{})", self.start, self.end)
    }
}
