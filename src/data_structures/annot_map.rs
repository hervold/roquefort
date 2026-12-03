// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `AnnotMap`.
//!
//! The Rust `AnnotMap` is parameterized over a `Loc`-trait-implementing
//! location type; the wrapper mirrors its logic with plain `(refid, start, end)`
//! intervals instead.

use pyo3::prelude::*;
use std::collections::HashMap;

use crate::errors::err;

/// An entry returned by an `AnnotMap` `find` query.
#[pyclass(name = "AnnotationEntry", module = "roquefort")]
#[derive(Clone, Debug)]
pub struct AnnotationEntry {
    data: Py<PyAny>,
    refid: String,
    start: i64,
    end: i64,
}

#[pymethods]
impl AnnotationEntry {
    /// The data stored at the location.
    fn data(&self) -> Py<PyAny> {
        self.data.clone()
    }

    /// The reference sequence identifier.
    fn refid(&self) -> String {
        self.refid.clone()
    }

    /// The start position (inclusive).
    fn start(&self) -> i64 {
        self.start
    }

    /// The end position (exclusive).
    fn end(&self) -> i64 {
        self.end
    }

    /// The interval (as a tuple `(start, end)`, end exclusive).
    fn interval(&self) -> (i64, i64) {
        (self.start, self.end)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("AnnotationEntry({:?}, {}..{}, {:?})", self.refid, self.start, self.end, self.data.bind(py))
    }
}

/// An efficient container for querying annotations, using a hash map from
/// reference sequence identifier to an interval tree.
#[pyclass(name = "AnnotMap", module = "roquefort")]
pub struct AnnotMap {
    refid_itrees: HashMap<String, bio::data_structures::interval_tree::IntervalTree<i64, Py<PyAny>>>,
    len: usize,
}

#[pymethods]
impl AnnotMap {
    /// Create a new, empty annotation map.
    #[new]
    fn new() -> Self {
        AnnotMap {
            refid_itrees: HashMap::new(),
            len: 0,
        }
    }

    /// Insert `data` at the interval `[start, end)` of reference `refid`.
    fn insert(&mut self, refid: &str, start: i64, end: i64, data: Py<PyAny>) -> PyResult<()> {
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        let itree = self.refid_itrees.entry(refid.to_string()).or_default();
        itree.insert(start..end, data);
        self.len += 1;
        Ok(())
    }

    /// Find all annotations overlapping `[start, end)` on reference `refid`.
    ///
    /// Returns a list of `AnnotationEntry` objects.
    fn find(&self, refid: &str, start: i64, end: i64) -> PyResult<Vec<AnnotationEntry>> {
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        let mut out = Vec::new();
        if let Some(itree) = self.refid_itrees.get(refid) {
            for entry in itree.find(start..end) {
                out.push(AnnotationEntry {
                    data: entry.data().clone(),
                    refid: refid.to_string(),
                    start: entry.interval().start,
                    end: entry.interval().end,
                });
            }
        }
        Ok(out)
    }

    /// Number of annotations in the map.
    fn len(&self) -> usize {
        self.len
    }

    fn __len__(&self) -> usize {
        self.len
    }

    fn __repr__(&self) -> String {
        format!("AnnotMap(len={})", self.len)
    }
}
