// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `RankSelect` data structure.

use pyo3::prelude::*;

use crate::errors::err;

/// A rank/select data structure over a bit vector.
#[pyclass(name = "RankSelect", module = "roquefort")]
pub struct RankSelect {
    inner: bio::data_structures::rank_select::RankSelect,
    n: usize,
    k: usize,
}

#[pymethods]
impl RankSelect {
    /// Create a new instance.
    ///
    /// - `bits` - a sequence of bools (the bit vector)
    /// - `k` - superblock sampling rate (>= 1)
    #[new]
    #[pyo3(signature = (bits, k))]
    fn new(bits: Vec<bool>, k: usize) -> PyResult<Self> {
        if k == 0 {
            return err("k must be >= 1");
        }
        use bv::BitVec;
        let mut bitvec: BitVec<u8> = BitVec::new();
        for b in &bits {
            bitvec.push(*b);
        }
        let inner = bio::data_structures::rank_select::RankSelect::new(bitvec, k);
        Ok(RankSelect {
            inner,
            n: bits.len(),
            k,
        })
    }

    /// The 1-rank of bit `i` (number of 1-bits up to and including `i`), or `None` if out of range.
    fn rank_1(&self, i: usize) -> Option<u64> {
        self.inner.rank_1(i as u64)
    }

    /// The 0-rank of bit `i`, or `None` if out of range.
    fn rank_0(&self, i: usize) -> Option<u64> {
        self.inner.rank_0(i as u64)
    }

    /// The smallest bit with 1-rank `j`, or `None` if out of range.
    fn select_1(&self, j: u64) -> Option<u64> {
        // The Rust implementation panics on an empty structure; mirror the
        // empty-vector semantics instead (no bit exists).
        if self.n == 0 {
            return None;
        }
        self.inner.select_1(j)
    }

    /// The smallest bit with 0-rank `j`, or `None` if out of range.
    fn select_0(&self, j: u64) -> Option<u64> {
        if self.n == 0 {
            return None;
        }
        self.inner.select_0(j)
    }

    /// The i-th bit. Raises `ValueError` if out of range.
    fn get(&self, i: usize) -> PyResult<bool> {
        if i >= self.n {
            return err(format!("index out of range ({} >= {})", i, self.n));
        }
        Ok(self.inner.get(i as u64))
    }

    /// Append a bit to the end of the bit vector, updating the rank/select
    /// index.
    fn push(&mut self, bit: bool) {
        self.inner.push(bit);
        self.n += 1;
    }

    /// Append the given bits to the bit vector, updating the rank/select index.
    fn extend(&mut self, bits: Vec<bool>) {
        self.inner.extend(bits.iter().copied());
        self.n += bits.len();
    }

    /// The 1-rank of bit `i` (alias for `rank_1`), or `None` if out of range.
    fn rank(&self, i: usize) -> Option<u64> {
        self.inner.rank(i as u64)
    }

    /// The smallest bit with 1-rank `j` (alias for `select_1`), or `None` if out of range.
    fn select(&self, j: u64) -> Option<u64> {
        self.select_1(j)
    }

    /// Number of bits in the vector.
    fn len(&self) -> usize {
        self.n
    }

    fn __len__(&self) -> usize {
        self.n
    }

    /// The sampling rate used to build the structure.
    fn k(&self) -> usize {
        self.k
    }

    fn __repr__(&self) -> String {
        format!("RankSelect(n={}, k={})", self.n, self.k)
    }
}
