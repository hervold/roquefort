// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! roquefort — a Pythonic wrapper for the rust-bio bioinformatics library.

mod errors;
mod pattern_matching;

use pyo3::prelude::*;

#[pymodule]
fn _roquefort(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pattern_matching::KMP>()?;
    m.add_class::<pattern_matching::Horspool>()?;
    m.add_class::<pattern_matching::ShiftAnd>()?;
    m.add_class::<pattern_matching::BOM>()?;
    m.add_class::<pattern_matching::BNDM>()?;
    m.add_class::<pattern_matching::Ukkonen>()?;
    m.add_class::<pattern_matching::Myers>()?;
    m.add_class::<pattern_matching::MyersBuilder>()?;
    Ok(())
}
