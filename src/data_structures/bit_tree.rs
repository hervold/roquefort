// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio `bit_tree` data structures.
//!
//! Fenwick trees supporting prefix-max (`MaxBitTree`) and prefix-sum
//! (`SumBitTree`) queries in O(log n).

use pyo3::prelude::*;

use crate::errors::err;

/// Fenwick tree specialized for prefix-max.
///
/// Values are `(score, position)` tuples, compared lexicographically.
/// `get(i)` returns the largest tuple that has been set at position `j <= i`.
#[pyclass(name = "MaxBitTree", module = "roquefort")]
pub struct MaxBitTree {
    inner: bio::data_structures::bit_tree::MaxBitTree<(i64, i64)>,
    len: usize,
}

#[pymethods]
impl MaxBitTree {
    /// Create a new bit tree with `len` elements.
    #[new]
    fn new(len: usize) -> Self {
        MaxBitTree {
            inner: bio::data_structures::bit_tree::MaxBitTree::new(len),
            len,
        }
    }

    /// Set the value at position `idx`; `val` will be returned for any
    /// `get(j)` where `j >= idx`, if it is the maximum value inserted between
    /// 0 and `j`. Inserting a value smaller than an already-inserted value
    /// at the same index has no effect.
    fn set(&mut self, idx: usize, value: (i64, i64)) -> PyResult<()> {
        if idx >= self.len {
            return err(format!("index out of range ({} >= {})", idx, self.len));
        }
        self.inner.set(idx, value);
        Ok(())
    }

    /// Get the largest tuple set at position `j <= idx`.
    fn get(&self, idx: usize) -> PyResult<(i64, i64)> {
        if idx >= self.len {
            return err(format!("index out of range ({} >= {})", idx, self.len));
        }
        Ok(self.inner.get(idx))
    }

    /// Number of elements in the tree.
    fn len(&self) -> usize {
        self.len
    }

    fn __len__(&self) -> usize {
        self.len
    }

    fn __repr__(&self) -> String {
        format!("MaxBitTree(len={})", self.len)
    }
}

/// Fenwick tree specialized for prefix-sum.
#[pyclass(name = "SumBitTree", module = "roquefort")]
pub struct SumBitTree {
    inner: bio::data_structures::bit_tree::SumBitTree<i64>,
    len: usize,
}

#[pymethods]
impl SumBitTree {
    /// Create a new bit tree with `len` elements.
    #[new]
    fn new(len: usize) -> Self {
        SumBitTree {
            inner: bio::data_structures::bit_tree::SumBitTree::new(len),
            len,
        }
    }

    /// Set the value at position `idx`.
    fn set(&mut self, idx: usize, value: i64) -> PyResult<()> {
        if idx >= self.len {
            return err(format!("index out of range ({} >= {})", idx, self.len));
        }
        self.inner.set(idx, value);
        Ok(())
    }

    /// Get the prefix sum of values set at positions `j <= idx`.
    fn get(&self, idx: usize) -> PyResult<i64> {
        if idx >= self.len {
            return err(format!("index out of range ({} >= {})", idx, self.len));
        }
        Ok(self.inner.get(idx))
    }

    /// Number of elements in the tree.
    fn len(&self) -> usize {
        self.len
    }

    fn __len__(&self) -> usize {
        self.len
    }

    fn __repr__(&self) -> String {
        format!("SumBitTree(len={})", self.len)
    }
}
