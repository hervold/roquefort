// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio FM-index and FMD-index.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

use bio::data_structures::fmindex::{
    BackwardSearchResult as RustBackwardSearchResult, FMIndex as RustFMIndex,
    FMIndexable, FMDIndex as RustFMDIndex,
};
use bio::data_structures::bwt::Occ as RustOcc;

/// The result of an FM-index backward search.
///
/// `status` is one of `"complete"`, `"partial"` or `"absent"`.
/// `interval` is the suffix array interval for the matched portion (`None`
/// when absent). `matched_len` is the length of the matched suffix (nonzero
/// for partial matches).
#[pyclass(name = "BackwardSearchResult", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackwardSearchResult {
    status: String,
    interval: Option<crate::data_structures::interval::Interval>,
    matched_len: usize,
}

#[pymethods]
impl BackwardSearchResult {
    /// "complete", "partial" or "absent".
    #[getter]
    fn status(&self) -> &str {
        &self.status
    }

    /// The suffix array interval, or `None` if the pattern was not found.
    #[getter]
    fn interval(&self) -> Option<crate::data_structures::interval::Interval> {
        self.interval.clone()
    }

    /// Length of the matched suffix (nonzero for partial matches).
    #[getter]
    fn matched_len(&self) -> usize {
        self.matched_len
    }

    fn __repr__(&self) -> String {
        format!(
            "BackwardSearchResult(status={:?}, interval={:?}, matched_len={})",
            self.status, self.interval, self.matched_len
        )
    }
}

/// The Fast Index in Minute space (FM-index).
///
/// Owns the BWT, less array and Occ table.
#[pyclass(name = "FMIndex", module = "roquefort")]
pub struct FMIndex {
    inner: RustFMIndex<Vec<u8>, Vec<usize>, RustOcc>,
}

impl FMIndex {
    pub(crate) fn from_owned(
        bwt: Vec<u8>,
        less: Vec<usize>,
        occ: RustOcc,
    ) -> Self {
        FMIndex {
            inner: RustFMIndex::new(bwt, less, occ),
        }
    }

    pub(crate) fn inner(&self) -> &RustFMIndex<Vec<u8>, Vec<usize>, RustOcc> {
        &self.inner
    }
}

#[pymethods]
impl FMIndex {
    /// Create a new FM-index.
    ///
    /// `bwt` - the BWT of the text
    /// `less` - the less array of the BWT
    /// `occ` - the Occ table of the BWT
    #[new]
    #[pyo3(signature = (bwt, less, occ))]
    fn new(
        py: Python<'_>,
        bwt: PyBuffer<u8>,
        less: Vec<usize>,
        occ: &crate::data_structures::bwt::Occ,
    ) -> PyResult<Self> {
        let bwt = buffer_to_vec(py, &bwt)?;
        if bwt.is_empty() {
            return err("bwt cannot be empty");
        }
        if less.is_empty() {
            return err("less cannot be empty");
        }
        Ok(FMIndex::from_owned(bwt, less, occ.inner().clone()))
    }

    /// Get the occurrence count of symbol `a` in BWT[..r+1].
    fn occ(&self, r: usize, a: u8) -> usize {
        use bio::data_structures::fmindex::FMIndexable;
        self.inner.occ(r, a)
    }

    /// Get the less array value for symbol `a`.
    fn less(&self, a: u8) -> usize {
        use bio::data_structures::fmindex::FMIndexable;
        self.inner.less(a)
    }

    /// Perform a backward search for `pattern`.
    ///
    /// Returns a `BackwardSearchResult` with `.status`, `.interval` and
    /// `.matched_len`.
    fn backward_search(
        &self,
        py: Python<'_>,
        pattern: PyBuffer<u8>,
    ) -> PyResult<BackwardSearchResult> {
        let pattern = buffer_to_vec(py, &pattern)?;
        let result = self.inner.backward_search(pattern.iter());
        Ok(match result {
            RustBackwardSearchResult::Complete(interval) => BackwardSearchResult {
                status: "complete".to_string(),
                interval: Some(crate::data_structures::interval::Interval {
                    start: interval.lower as i64,
                    end: interval.upper as i64,
                }),
                matched_len: pattern.len(),
            },
            RustBackwardSearchResult::Partial(interval, matched_len) => BackwardSearchResult {
                status: "partial".to_string(),
                interval: Some(crate::data_structures::interval::Interval {
                    start: interval.lower as i64,
                    end: interval.upper as i64,
                }),
                matched_len,
            },
            RustBackwardSearchResult::Absent => BackwardSearchResult {
                status: "absent".to_string(),
                interval: None,
                matched_len: 0,
            },
        })
    }

    fn __repr__(&self) -> String {
        format!("FMIndex(bwt_len={})", self.inner.bwt().len())
    }
}

/// A bi-interval on the suffix array of the forward and reverse strand of a DNA text.
#[pyclass(name = "BiInterval", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BiInterval {
    inner: bio::data_structures::fmindex::BiInterval,
}

impl BiInterval {
    pub(crate) fn from_inner(inner: bio::data_structures::fmindex::BiInterval) -> Self {
        BiInterval { inner }
    }
}

#[pymethods]
impl BiInterval {
    /// The forward-strand interval.
    fn forward(&self) -> crate::data_structures::interval::Interval {
        let interval = self.inner.forward();
        crate::data_structures::interval::Interval {
            start: interval.lower as i64,
            end: interval.upper as i64,
        }
    }

    /// The reverse-complement interval.
    fn revcomp(&self) -> crate::data_structures::interval::Interval {
        let interval = self.inner.revcomp();
        crate::data_structures::interval::Interval {
            start: interval.lower as i64,
            end: interval.upper as i64,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "BiInterval(forward={:?}, revcomp={:?})",
            self.forward(),
            self.revcomp()
        )
    }
}

/// A supermaximal exact match result.
#[pyclass(name = "Smem", module = "roquefort")]
#[derive(Clone, Debug)]
pub struct Smem {
    biinterval: BiInterval,
    pattern_position: usize,
    smem_len: usize,
}

impl Smem {
    pub(crate) fn new(
        biinterval: BiInterval,
        pattern_position: usize,
        smem_len: usize,
    ) -> Self {
        Smem {
            biinterval,
            pattern_position,
            smem_len,
        }
    }
}

#[pymethods]
impl Smem {
    /// The forward-strand interval.
    fn forward(&self) -> crate::data_structures::interval::Interval {
        self.biinterval.forward()
    }

    /// The reverse-complement interval.
    fn revcomp(&self) -> crate::data_structures::interval::Interval {
        self.biinterval.revcomp()
    }

    /// The bi-interval (forward and reverse strands).
    fn biinterval(&self) -> BiInterval {
        self.biinterval.clone()
    }

    /// The position on the pattern where the match starts.
    fn pattern_position(&self) -> usize {
        self.pattern_position
    }

    /// The length of the supermaximal exact match.
    fn smem_len(&self) -> usize {
        self.smem_len
    }

    fn __repr__(&self) -> String {
        format!(
            "Smem(forward={:?}, revcomp={:?}, pattern_position={}, smem_len={})",
            self.forward(),
            self.revcomp(),
            self.pattern_position,
            self.smem_len
        )
    }
}

/// The FMD-index for linear time search of supermaximal exact matches on the
/// forward and reverse strand of DNA texts (Li, 2012).
///
/// Expects an FM-index built on a BWT of a DNA text (with N) consisting of
/// the concatenation of a text and its reverse complement, separated by the
/// sentinel symbol `$` (e.g. T$R$).
#[pyclass(name = "FMDIndex", module = "roquefort")]
pub struct FMDIndex {
    inner: RustFMDIndex<Vec<u8>, Vec<usize>, RustOcc>,
}

#[pymethods]
impl FMDIndex {
    /// Create a new FMD-index from an FM-index.
    ///
    /// The text must be over the DNA alphabet (including N) with the sentinel
    /// `$`. Raises `ValueError` if the BWT is not over that alphabet.
    #[new]
    fn new(fm: &FMIndex) -> PyResult<Self> {
        // The Rust `from` impl asserts the alphabet is DNA with N; catch that
        // panic and convert it to a ValueError.
        let fm_clone = fm.inner().clone();
        let result = std::panic::catch_unwind(|| RustFMDIndex::from(fm_clone));
        match result {
            Ok(inner) => Ok(FMDIndex { inner }),
            Err(_) => err(
                "expecting BWT over the DNA alphabet (including N) with the sentinel $",
            ),
        }
    }

    /// Find supermaximal exact matches (of length >= l) of `pattern` that
    /// overlap position `i` in the pattern.
    ///
    /// Returns a list of `Smem` objects.
    fn smems(
        &self,
        py: Python<'_>,
        pattern: PyBuffer<u8>,
        i: usize,
        l: usize,
    ) -> PyResult<Vec<Smem>> {
        let pattern = buffer_to_vec(py, &pattern)?;
        if pattern.is_empty() {
            return err("pattern cannot be empty");
        }
        if i >= pattern.len() {
            return err(format!(
                "pattern position out of range ({} >= {})",
                i,
                pattern.len()
            ));
        }
        let matches = self.inner.smems(&pattern, i, l);
        Ok(matches
            .into_iter()
            .map(|(biinterval, pattern_position, smem_len)| {
                Smem::new(BiInterval::from_inner(biinterval), pattern_position, smem_len)
            })
            .collect())
    }

    /// Find all supermaximal exact matches (of length >= l) of `pattern`.
    fn all_smems(
        &self,
        py: Python<'_>,
        pattern: PyBuffer<u8>,
        l: usize,
    ) -> PyResult<Vec<Smem>> {
        let pattern = buffer_to_vec(py, &pattern)?;
        if pattern.is_empty() {
            return err("pattern cannot be empty");
        }
        let matches = self.inner.all_smems(&pattern, l);
        Ok(matches
            .into_iter()
            .map(|(biinterval, pattern_position, smem_len)| {
                Smem::new(BiInterval::from_inner(biinterval), pattern_position, smem_len)
            })
            .collect())
    }

    /// Initialize an interval with the given start character.
    fn init_interval_with(&self, a: u8) -> BiInterval {
        BiInterval::from_inner(self.inner.init_interval_with(a))
    }

    /// Initialize the interval for the empty pattern (the whole suffix array).
    fn init_interval(&self) -> BiInterval {
        BiInterval::from_inner(self.inner.init_interval())
    }

    /// Backward extension of `interval` with character `a`.
    fn backward_ext(
        &self,
        interval: &BiInterval,
        a: u8,
    ) -> BiInterval {
        BiInterval::from_inner(self.inner.backward_ext(&interval.inner, a))
    }

    /// Forward extension of `interval` with character `a`.
    fn forward_ext(
        &self,
        interval: &BiInterval,
        a: u8,
    ) -> BiInterval {
        BiInterval::from_inner(self.inner.forward_ext(&interval.inner, a))
    }

    fn __repr__(&self) -> String {
        format!("FMDIndex(bwt_len={})", self.inner.bwt().len())
    }
}
