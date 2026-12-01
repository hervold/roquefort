// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `BitEnc` bit-encoding data structure.

use pyo3::prelude::*;

use crate::errors::err;

/// A sequence of bit-encoded values.
///
/// Values are stored packed into 32-bit blocks with the given encoding width
/// (1-8 bits per value).
#[pyclass(name = "BitEnc", module = "roquefort")]
pub struct BitEnc {
    inner: bio::data_structures::bitenc::BitEnc,
    width: usize,
}

#[pymethods]
impl BitEnc {
    /// Create a new instance with a given encoding width (1-8 bits).
    #[new]
    fn new(width: usize) -> PyResult<Self> {
        if width == 0 || width > 8 {
            return err("width must be in 1..=8");
        }
        Ok(BitEnc {
            inner: bio::data_structures::bitenc::BitEnc::new(width),
            width,
        })
    }

    /// Create a new instance with a given capacity and encoding width.
    #[staticmethod]
    fn with_capacity(width: usize, n: usize) -> PyResult<Self> {
        if width == 0 || width > 8 {
            return err("width must be in 1..=8");
        }
        Ok(BitEnc {
            inner: bio::data_structures::bitenc::BitEnc::with_capacity(width, n),
            width,
        })
    }

    /// Check that `value` fits in the encoding width.
    fn check_value(&self, value: u8) -> PyResult<()> {
        let max = 1u16 << self.width;
        if u16::from(value) >= max {
            return err(format!(
                "value ({}) does not fit in {} bits",
                value,
                self.width
            ));
        }
        Ok(())
    }

    /// Append a value to the encoding.
    fn push(&mut self, value: u8) -> PyResult<()> {
        self.check_value(value)?;
        self.inner.push(value);
        Ok(())
    }

    /// Append the given value to the encoding `n` times.
    fn push_values(&mut self, n: usize, value: u8) -> PyResult<()> {
        self.check_value(value)?;
        self.inner.push_values(n, value);
        Ok(())
    }

    /// Replace the value at position `i` with `value`.
    fn set(&mut self, i: usize, value: u8) -> PyResult<()> {
        if i >= self.inner.nr_symbols() {
            return err(format!(
                "index out of range ({} >= {})",
                i,
                self.inner.nr_symbols()
            ));
        }
        self.check_value(value)?;
        self.inner.set(i, value);
        Ok(())
    }

    /// Get the value at position `i`, or `None` if `i` is out of range.
    fn get(&self, i: usize) -> Option<u8> {
        self.inner.get(i)
    }

    /// Iterate over the stored values (eager list).
    fn iter(&self) -> Vec<usize> {
        self.inner.iter().map(|v| v as usize).collect()
    }

    /// Clear the sequence.
    fn clear(&mut self) {
        self.inner.clear();
    }

    /// The encoding width (bits per value).
    fn width(&self) -> usize {
        self.width
    }

    /// Number of blocks used by the encoding.
    fn nr_blocks(&self) -> usize {
        self.inner.nr_blocks()
    }

    /// Number of symbols encoded.
    fn nr_symbols(&self) -> usize {
        self.inner.nr_symbols()
    }

    /// Is the encoded sequence empty?
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn __len__(&self) -> usize {
        self.inner.nr_symbols()
    }

    fn __eq__(&self, other: &BitEnc) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        format!("BitEnc({:?})", self.inner.iter().collect::<Vec<u8>>())
    }
}
