// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `InterpolationTable`.
//!
//! The Rust `InterpolationTable` takes a `Fn(f64) -> f64` closure, which
//! does not fit the constrained-scorer convention. The table is therefore
//! implemented directly in the wrapper: the Python callable is invoked at
//! construction time to sample the function, and lookups interpolate
//! between the sampled values. This mirrors the rust-bio algorithm exactly
//! (including its edge cases).

use pyo3::prelude::*;

use crate::errors::err;

/// Fast lookup table for arbitrary floating point functions.
///
/// `func` is a Python callable `f(x) -> float`. Values outside `[min_x, max_x)`
/// fall back to calling `func` directly.
#[pyclass(name = "InterpolationTable", module = "roquefort")]
pub struct InterpolationTable {
    inner: Vec<f64>,
    func: Py<PyAny>,
    offset: usize,
    min_x: f64,
    max_x: f64,
    shift: f64,
}

#[inline]
fn interpolate(a: f64, b: f64, fraction: f64) -> f64 {
    a * (1.0 - fraction) + b * fraction
}

#[pymethods]
impl InterpolationTable {
    /// Create a new `InterpolationTable`.
    ///
    /// - `min_x` - minimum sample value
    /// - `max_x` - maximum sample value
    /// - `frac_digits` - number of fraction digits to store in sample (>= 0)
    /// - `func` - callable to emulate
    #[new]
    #[pyo3(signature = (min_x, max_x, frac_digits, func))]
    fn new(
        py: Python<'_>,
        min_x: f64,
        max_x: f64,
        frac_digits: i32,
        func: Py<PyAny>,
    ) -> PyResult<Self> {
        if frac_digits < 0 {
            return err("frac_digits must be >= 0");
        }
        if !(min_x < max_x) {
            return err("min_x must be less than max_x");
        }
        let shift = 10.0_f64.powi(frac_digits);
        let offset = (min_x * shift) as usize;
        let mut table = InterpolationTable {
            inner: Vec::new(),
            func: func.clone_ref(py),
            offset,
            min_x,
            max_x,
            shift,
        };

        let index = |x: f64| -> usize { (x * shift) as usize - offset };
        for i in index(min_x)..index(max_x) {
            let x = i as f64 / shift;
            let v = func.call1(py, (x,))?;
            let v: f64 = v.extract(py)?;
            table.inner.push(v);
        }

        Ok(table)
    }

    /// Lookup the value of `x` in the table, interpolating between the
    /// sampled values if necessary. Values outside `[min_x, max_x)` fall back
    /// to calling `func` directly.
    fn get(&self, py: Python<'_>, x: f64) -> PyResult<f64> {
        if x < self.min_x || x >= self.max_x {
            let v = self.func.call1(py, (x,))?;
            return v.extract(py);
        }
        let i = (x * self.shift) as usize - self.offset;
        let fraction = (x * self.shift - i as f64) / self.shift;
        if i + 1 >= self.inner.len() {
            // Mirror rust-bio's fallback behavior for the edge case where the
            // interpolated index is out of range.
            let v = self.func.call1(py, (x,))?;
            return v.extract(py);
        }
        Ok(interpolate(self.inner[i], self.inner[i + 1], fraction))
    }

    fn __repr__(&self) -> String {
        format!(
            "InterpolationTable(min_x={}, max_x={}, frac_digits={})",
            self.min_x,
            self.max_x,
            self.shift.log10() as i32
        )
    }
}
