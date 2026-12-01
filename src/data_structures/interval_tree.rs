// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio interval trees.
//!
//! Both trees are concretized to `i64` intervals and store arbitrary Python
//! objects as data.

use pyo3::prelude::*;

use crate::errors::err;

/// An entry returned by an interval tree `find` query.
///
/// Wraps the data stored at an interval together with that interval.
#[pyclass(name = "IntervalEntry", module = "roquefort")]
#[derive(Clone, Debug)]
pub struct IntervalEntry {
    data: Py<PyAny>,
    start: i64,
    end: i64,
}

#[pymethods]
impl IntervalEntry {
    /// The data stored at the interval.
    fn data(&self) -> Py<PyAny> {
        self.data.clone()
    }

    /// The interval (as a tuple `(start, end)`, end exclusive).
    fn interval(&self) -> (i64, i64) {
        (self.start, self.end)
    }

    /// The start position (inclusive).
    fn start(&self) -> i64 {
        self.start
    }

    /// The end position (exclusive).
    fn end(&self) -> i64 {
        self.end
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        format!("IntervalEntry({}..{}, {:?})", self.start, self.end, self.data.bind(py))
    }
}

/// An augmented AVL-tree for storing intervals with data.
#[pyclass(name = "IntervalTree", module = "roquefort")]
pub struct IntervalTree {
    inner: bio::data_structures::interval_tree::IntervalTree<i64, Py<PyAny>>,
    len: usize,
}

#[pymethods]
impl IntervalTree {
    /// Create a new, empty interval tree.
    ///
    /// `items` may be an optional iterable of `(start, end, data)` tuples.
    #[new]
    #[pyo3(signature = (items=None))]
    fn new(items: Option<Vec<(i64, i64, Py<PyAny>)>>) -> PyResult<Self> {
        let mut tree = IntervalTree {
            inner: bio::data_structures::interval_tree::IntervalTree::new(),
            len: 0,
        };
        if let Some(items) = items {
            for (start, end, data) in items {
                tree.insert(start, end, data)?;
            }
        }
        Ok(tree)
    }

    /// Insert `data` at the interval `[start, end)`.
    fn insert(&mut self, start: i64, end: i64, data: Py<PyAny>) -> PyResult<()> {
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        self.inner.insert(start..end, data);
        self.len += 1;
        Ok(())
    }

    /// Find all intervals overlapping `[start, end)`.
    ///
    /// Returns a list of `IntervalEntry` objects.
    fn find(&self, start: i64, end: i64) -> PyResult<Vec<IntervalEntry>> {
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        let entries = self.inner.find(start..end);
        Ok(entries
            .map(|e| IntervalEntry {
                data: e.data().clone(),
                start: e.interval().start,
                end: e.interval().end,
            })
            .collect())
    }

    /// Mutable access to the data of entries overlapping `[start, end)`.
    ///
    /// In Python, data objects are passed by reference, so mutations to the
    /// returned objects are visible in the tree.
    fn find_mut(&self, start: i64, end: i64) -> PyResult<Vec<IntervalEntry>> {
        // pyo3 cannot lend mutable access to the stored Py<PyAny> through a
        // shared borrow, so `find_mut` returns the same entries as `find`.
        self.find(start, end)
    }

    /// Number of entries in the tree.
    fn len(&self) -> usize {
        self.len
    }

    fn __len__(&self) -> usize {
        self.len
    }

    fn __repr__(&self) -> String {
        format!("IntervalTree(len={})", self.len)
    }
}

/// An array-backed interval tree (the IITree).
///
/// Intervals are stored in a sorted array; call `index()` after inserting
/// before querying.
#[pyclass(name = "ArrayBackedIntervalTree", module = "roquefort")]
pub struct ArrayBackedIntervalTree {
    inner: bio::data_structures::interval_tree::ArrayBackedIntervalTree<i64, Py<PyAny>>,
    len: usize,
    indexed: bool,
}

#[pymethods]
impl ArrayBackedIntervalTree {
    /// Create a new, empty array-backed interval tree.
    ///
    /// `items` may be an optional iterable of `(start, end, data)` tuples;
    /// the tree is indexed automatically.
    #[new]
    #[pyo3(signature = (items=None))]
    fn new(items: Option<Vec<(i64, i64, Py<PyAny>)>>) -> PyResult<Self> {
        let mut tree = ArrayBackedIntervalTree {
            inner: bio::data_structures::interval_tree::ArrayBackedIntervalTree::new(),
            len: 0,
            indexed: false,
        };
        if let Some(items) = items {
            for (start, end, data) in items {
                tree.insert(start, end, data)?;
            }
            tree.index();
        }
        Ok(tree)
    }

    /// Insert `data` at the interval `[start, end)`.
    ///
    /// The tree must be re-indexed with `index()` before querying.
    fn insert(&mut self, start: i64, end: i64, data: Py<PyAny>) -> PyResult<()> {
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        self.inner.insert(start..end, data);
        self.len += 1;
        self.indexed = false;
        Ok(())
    }

    /// Build the internal index (sorts and indexes the entries).
    fn index(&mut self) {
        self.inner.index();
        self.indexed = true;
    }

    /// Find all intervals overlapping `[start, end)`.
    ///
    /// Raises `ValueError` if the tree has not been indexed yet.
    fn find(&self, start: i64, end: i64) -> PyResult<Vec<IntervalEntry>> {
        if !self.indexed {
            return err("this interval tree has not been indexed yet. Call `index()` first.");
        }
        if end < start {
            return err(format!(
                "interval end ({}) must be >= start ({})",
                end,
                start
            ));
        }
        let entries = self.inner.find(start..end);
        Ok(entries
            .into_iter()
            .map(|e| IntervalEntry {
                data: e.data().clone(),
                start: e.interval().start,
                end: e.interval().end,
            })
            .collect())
    }

    /// Number of entries in the tree.
    fn len(&self) -> usize {
        self.len
    }

    fn __len__(&self) -> usize {
        self.len
    }

    fn __repr__(&self) -> String {
        format!("ArrayBackedIntervalTree(len={})", self.len)
    }
}
