// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio alignment algorithms.
//!
//! All sequence arguments accept any buffer-protocol object (`bytes`,
//! `bytearray`, `memoryview`, NumPy arrays of `uint8`, `array.array`, ...).

pub mod distance;
pub mod poa;
pub mod sparse;

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

use bio::alignment::pairwise::banded::Aligner as BandedAlignerRust;
use bio::alignment::pairwise::{
    Aligner as PairwiseAlignerRust, MatchParams, Scoring as RustScoring,
};
use bio::alignment::{Alignment as RustAlignment, AlignmentMode, AlignmentOperation};

/// Details of scoring for a pairwise (or banded) alignment.
///
/// A constrained scorer: the match and mismatch scores are constant
/// (no arbitrary callables). The clip penalties default to `MIN_SCORE`
/// ("negative infinity"), which corresponds to global alignment in the
/// standard modes.
#[pyclass(name = "Scoring", module = "roquefort")]
pub struct Scoring {
    inner: RustScoring<MatchParams>,
}

#[pymethods]
impl Scoring {
    /// Create a new scoring function.
    ///
    /// - `gap_open`, `gap_extend`: gap penalties (must be <= 0)
    /// - `match_score`: score for a match (must be >= 0)
    /// - `mismatch_score`: score for a mismatch (must be <= 0)
    /// - `xclip_prefix`, `xclip_suffix`, `yclip_prefix`, `yclip_suffix`:
    ///   clipping penalties (must be <= 0). Default to `MIN_SCORE`
    ///   ("negative infinity"), which is the global-alignment default.
    #[new]
    #[pyo3(signature = (
        gap_open,
        gap_extend,
        match_score,
        mismatch_score,
        xclip_prefix=None,
        xclip_suffix=None,
        yclip_prefix=None,
        yclip_suffix=None,
    ))]
    fn new(
        gap_open: i32,
        gap_extend: i32,
        match_score: i32,
        mismatch_score: i32,
        xclip_prefix: Option<i32>,
        xclip_suffix: Option<i32>,
        yclip_prefix: Option<i32>,
        yclip_suffix: Option<i32>,
    ) -> PyResult<Self> {
        if gap_open > 0 {
            return err("gap_open cannot be positive");
        }
        if gap_extend > 0 {
            return err("gap_extend cannot be positive");
        }
        if match_score < 0 {
            return err("match_score cannot be negative");
        }
        if mismatch_score > 0 {
            return err("mismatch_score cannot be positive");
        }
        for (name, value) in [
            ("xclip_prefix", xclip_prefix),
            ("xclip_suffix", xclip_suffix),
            ("yclip_prefix", yclip_prefix),
            ("yclip_suffix", yclip_suffix),
        ] {
            if let Some(v) = value {
                if v > 0 {
                    return err(format!("clipping penalty ({name}) cannot be positive"));
                }
            }
        }

        let mut scoring = RustScoring::from_scores(gap_open, gap_extend, match_score, mismatch_score);
        if let Some(v) = xclip_prefix {
            scoring.xclip_prefix = v;
        }
        if let Some(v) = xclip_suffix {
            scoring.xclip_suffix = v;
        }
        if let Some(v) = yclip_prefix {
            scoring.yclip_prefix = v;
        }
        if let Some(v) = yclip_suffix {
            scoring.yclip_suffix = v;
        }
        Ok(Scoring { inner: scoring })
    }

    /// Create a scoring function from gap open/extend and match/mismatch scores.
    ///
    /// The clip penalties default to `MIN_SCORE` ("negative infinity"), which
    /// is the global-alignment default.
    #[staticmethod]
    #[pyo3(signature = (gap_open, gap_extend, match_score, mismatch_score))]
    fn from_scores(
        gap_open: i32,
        gap_extend: i32,
        match_score: i32,
        mismatch_score: i32,
    ) -> PyResult<Self> {
        Self::new(
            gap_open,
            gap_extend,
            match_score,
            mismatch_score,
            None,
            None,
            None,
            None,
        )
    }

    /// Create a scoring function with simple match/mismatch scores.
    ///
    /// Gap penalties default to -1 (unit gap open/extend).
    #[staticmethod]
    #[pyo3(signature = (match_score, mismatch_score, *, gap_open=-1, gap_extend=-1))]
    fn match_mismatch(
        match_score: i32,
        mismatch_score: i32,
        gap_open: i32,
        gap_extend: i32,
    ) -> PyResult<Self> {
        Self::new(
            gap_open,
            gap_extend,
            match_score,
            mismatch_score,
            None,
            None,
            None,
            None,
        )
    }

    /// Gap open penalty (<= 0).
    #[getter]
    fn gap_open(&self) -> i32 {
        self.inner.gap_open
    }

    /// Gap extend penalty (<= 0).
    #[getter]
    fn gap_extend(&self) -> i32 {
        self.inner.gap_extend
    }

    /// Score for a match (>= 0).
    #[getter]
    fn match_score(&self) -> i32 {
        self.inner.match_scores.map(|(m, _)| m).unwrap_or(0)
    }

    /// Score for a mismatch (<= 0).
    #[getter]
    fn mismatch_score(&self) -> i32 {
        self.inner.match_scores.map(|(_, m)| m).unwrap_or(0)
    }

    /// Clipping penalty for the x prefix (<= 0).
    #[getter]
    fn xclip_prefix(&self) -> i32 {
        self.inner.xclip_prefix
    }

    /// Clipping penalty for the x suffix (<= 0).
    #[getter]
    fn xclip_suffix(&self) -> i32 {
        self.inner.xclip_suffix
    }

    /// Clipping penalty for the y prefix (<= 0).
    #[getter]
    fn yclip_prefix(&self) -> i32 {
        self.inner.yclip_prefix
    }

    /// Clipping penalty for the y suffix (<= 0).
    #[getter]
    fn yclip_suffix(&self) -> i32 {
        self.inner.yclip_suffix
    }

    fn __repr__(&self) -> String {
        format!(
            "Scoring(gap_open={}, gap_extend={}, match={}, mismatch={}, xclip_prefix={}, xclip_suffix={}, yclip_prefix={}, yclip_suffix={})",
            self.inner.gap_open,
            self.inner.gap_extend,
            self.inner.match_scores.map(|(m, _)| m).unwrap_or(0),
            self.inner.match_scores.map(|(_, m)| m).unwrap_or(0),
            self.inner.xclip_prefix,
            self.inner.xclip_suffix,
            self.inner.yclip_prefix,
            self.inner.yclip_suffix,
        )
    }
}

/// An alignment result.
///
/// The `operations` list is a list of `(tag, length)` tuples where `tag` is
/// one of `"match"`, `"subst"`, `"del"`, `"ins"`, `"xclip"`, `"yclip"` and
/// `length` is `None` for the non-clip operations and the clipped length for
/// the clip operations.
#[pyclass(name = "Alignment", module = "roquefort")]
pub struct Alignment {
    inner: RustAlignment,
    x: Vec<u8>,
    y: Vec<u8>,
}

impl Alignment {
    pub fn new(inner: RustAlignment, x: Vec<u8>, y: Vec<u8>) -> Self {
        Alignment { inner, x, y }
    }

    fn tag_of(op: &AlignmentOperation) -> &'static str {
        match op {
            AlignmentOperation::Match => "match",
            AlignmentOperation::Subst => "subst",
            AlignmentOperation::Del => "del",
            AlignmentOperation::Ins => "ins",
            AlignmentOperation::Xclip(_) => "xclip",
            AlignmentOperation::Yclip(_) => "yclip",
        }
    }

    fn len_of(op: &AlignmentOperation) -> Option<usize> {
        match op {
            AlignmentOperation::Xclip(n) | AlignmentOperation::Yclip(n) => Some(*n),
            _ => None,
        }
    }
}


impl Alignment {
    /// Build the column-aligned string for one sequence (x or y).
    ///
    /// For standard modes the implicit clipping is included: the prefix and
    /// suffix bases outside the aligned region are kept (with `-` in the
    /// other column). For `custom` mode the explicit clip operations are
    /// included. Gaps are `-`.
    fn aligned(&self, is_x: bool) -> Vec<u8> {
        let custom = self.inner.mode == AlignmentMode::Custom;
        let (seq, start, end, len) = if is_x {
            (&self.x, self.inner.xstart, self.inner.xend, self.inner.xlen)
        } else {
            (&self.y, self.inner.ystart, self.inner.yend, self.inner.ylen)
        };
        let (other_start, other_end, other_len) = if is_x {
            (self.inner.ystart, self.inner.yend, self.inner.ylen)
        } else {
            (self.inner.xstart, self.inner.xend, self.inner.xlen)
        };

        let mut out = Vec::new();

        if custom {
            let mut i = 0;
            for op in &self.inner.operations {
                match op {
                    AlignmentOperation::Match | AlignmentOperation::Subst => {
                        out.push(seq[i]);
                        i += 1;
                    }
                    AlignmentOperation::Del => {
                        if is_x {
                            out.push(b'-');
                        } else {
                            out.push(seq[i]);
                            i += 1;
                        }
                    }
                    AlignmentOperation::Ins => {
                        if is_x {
                            out.push(seq[i]);
                            i += 1;
                        } else {
                            out.push(b'-');
                        }
                    }
                    AlignmentOperation::Xclip(n) => {
                        if is_x {
                            for _ in 0..*n {
                                out.push(seq[i]);
                                i += 1;
                            }
                        } else {
                            out.extend(std::iter::repeat(b'-').take(*n));
                        }
                    }
                    AlignmentOperation::Yclip(n) => {
                        if is_x {
                            out.extend(std::iter::repeat(b'-').take(*n));
                        } else {
                            for _ in 0..*n {
                                out.push(seq[i]);
                                i += 1;
                            }
                        }
                    }
                }
            }
            return out;
        }

        // Prefix region: the bases outside the aligned region (implicit clip).
        let prefix_len = start.max(other_start);
        for i in 0..prefix_len {
            out.push(if i < start { seq[i] } else { b'-' });
        }

        // Aligned region (the operations).
        let mut i = start;
        for op in &self.inner.operations {
            match op {
                AlignmentOperation::Match | AlignmentOperation::Subst => {
                    out.push(seq[i]);
                    i += 1;
                }
                AlignmentOperation::Del => {
                    if is_x {
                        out.push(b'-');
                    } else {
                        out.push(seq[i]);
                        i += 1;
                    }
                }
                AlignmentOperation::Ins => {
                    if is_x {
                        out.push(seq[i]);
                        i += 1;
                    } else {
                        out.push(b'-');
                    }
                }
                AlignmentOperation::Xclip(n) => {
                    if is_x {
                        for _ in 0..*n {
                            out.push(seq[i]);
                            i += 1;
                        }
                    } else {
                        out.extend(std::iter::repeat(b'-').take(*n));
                    }
                }
                AlignmentOperation::Yclip(n) => {
                    if is_x {
                        out.extend(std::iter::repeat(b'-').take(*n));
                    } else {
                        for _ in 0..*n {
                            out.push(seq[i]);
                            i += 1;
                        }
                    }
                }
            }
        }

        // Suffix region: the bases outside the aligned region (implicit clip).
        let suffix_len = (len - end).max(other_len - other_end);
        for j in 0..suffix_len {
            out.push(if j < len - end { seq[end + j] } else { b'-' });
        }

        out
    }
}

#[pymethods]
impl Alignment {
    /// Smith-Waterman alignment score.
    #[getter]
    fn score(&self) -> i32 {
        self.inner.score
    }

    /// Start position of the alignment in x.
    #[getter]
    fn xstart(&self) -> usize {
        self.inner.xstart
    }

    /// Start position of the alignment in y.
    #[getter]
    fn ystart(&self) -> usize {
        self.inner.ystart
    }

    /// End position of the alignment in x (exclusive).
    #[getter]
    fn xend(&self) -> usize {
        self.inner.xend
    }

    /// End position of the alignment in y (exclusive).
    #[getter]
    fn yend(&self) -> usize {
        self.inner.yend
    }

    /// Length of x.
    #[getter]
    fn xlen(&self) -> usize {
        self.inner.xlen
    }

    /// Length of y.
    #[getter]
    fn ylen(&self) -> usize {
        self.inner.ylen
    }

    /// Alignment mode: `"global"`, `"semiglobal"`, `"local"` or `"custom"`.
    #[getter]
    fn mode(&self) -> &'static str {
        match self.inner.mode {
            AlignmentMode::Global => "global",
            AlignmentMode::Semiglobal => "semiglobal",
            AlignmentMode::Local => "local",
            AlignmentMode::Custom => "custom",
        }
    }

    /// The alignment operations, as a list of `(tag, length)` tuples.
    #[getter]
    fn operations(&self) -> Vec<(&'static str, Option<usize>)> {
        self.inner
            .operations
            .iter()
            .map(|op| (Self::tag_of(op), Self::len_of(op)))
            .collect()
    }

    /// The aligned x sequence (with `-` for gaps).
    ///
    /// For standard modes the implicit clipping is included: the prefix and
    /// suffix bases outside the aligned region are kept (with `-` in the
    /// y column for those bases). For `custom` mode the explicit clip
    /// operations are included.
    #[getter]
    fn x(&self) -> Vec<u8> {
        self.aligned(true)
    }

    /// The aligned y sequence (with `-` for gaps).
    ///
    /// See [`Alignment::x`] for the exact semantics.
    #[getter]
    fn y(&self) -> Vec<u8> {
        self.aligned(false)
    }

    /// Number of bases in x that are aligned.
    #[getter]
    fn x_aln_len(&self) -> usize {
        self.inner.x_aln_len()
    }

    /// Number of bases in y that are aligned.
    #[getter]
    fn y_aln_len(&self) -> usize {
        self.inner.y_aln_len()
    }

    /// The optimal path in the alignment matrix, as a list of
    /// `(x_i, y_i, tag, length)` tuples.
    fn path(&self) -> Vec<(usize, usize, &'static str, Option<usize>)> {
        self.inner
            .path()
            .into_iter()
            .map(|(x_i, y_i, op)| (x_i, y_i, Self::tag_of(&op), Self::len_of(&op)))
            .collect()
    }

    /// The CIGAR string of the alignment.
    ///
    /// Not supported for `global` or `local` modes (as in rust-bio).
    fn cigar(&self, hard_clip: bool) -> PyResult<String> {
        if matches!(
            self.inner.mode,
            AlignmentMode::Global | AlignmentMode::Local
        ) {
            return err("cigar is not supported for Global or Local alignment mode");
        }
        Ok(self.inner.cigar(hard_clip))
    }

    /// Pretty-formatted alignment (3 lines per block, of `ncol` columns).
    fn pretty(&self, ncol: usize) -> String {
        self.inner
            .pretty(self.x.as_slice(), self.y.as_slice(), ncol)
    }

    fn __eq__(&self, other: &Alignment) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.score.hash(&mut h);
        self.inner.xstart.hash(&mut h);
        self.inner.ystart.hash(&mut h);
        self.inner.xend.hash(&mut h);
        self.inner.yend.hash(&mut h);
        self.inner.xlen.hash(&mut h);
        self.inner.ylen.hash(&mut h);
        self.inner.operations.hash(&mut h);
        // AlignmentMode doesn't implement Hash; hash its discriminant instead.
        std::mem::discriminant(&self.inner.mode).hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!(
            "Alignment(score={}, xstart={}, ystart={}, xend={}, yend={}, mode={:?})",
            self.inner.score,
            self.inner.xstart,
            self.inner.ystart,
            self.inner.xend,
            self.inner.yend,
            self.inner.mode,
        )
    }
}

/// Smith-Waterman pairwise aligner (global / semiglobal / local / custom).
#[pyclass(name = "Aligner", module = "roquefort")]
pub struct Aligner {
    inner: PairwiseAlignerRust<MatchParams>,
}

#[pymethods]
impl Aligner {
    /// Create a new pairwise aligner for the given scoring function.
    #[new]
    fn new(scoring: &Scoring) -> Self {
        Aligner {
            inner: PairwiseAlignerRust::with_scoring(scoring.inner.clone()),
        }
    }

    /// Global alignment of x against y (x is the query, y the reference).
    #[pyo3(name = "global_")]
    fn global(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.global(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }

    /// Semiglobal alignment of x against y (x is global, y is local).
    #[pyo3(name = "semiglobal")]
    fn semiglobal(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.semiglobal(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }

    /// Local alignment of x against y.
    fn local(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.local(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }

    /// Custom alignment with the clip penalties from the scoring function.
    fn custom(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.custom(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }
}

/// Banded Smith-Waterman aligner.
///
/// Uses k-mer matches to build a band around the alignment, making it much
/// faster for long sequences. `k` is the k-mer length used in constructing
/// the band and `w` is the width of the band.
#[pyclass(name = "BandedAligner", module = "roquefort")]
pub struct BandedAligner {
    inner: BandedAlignerRust<MatchParams>,
}

#[pymethods]
impl BandedAligner {
    /// Create a new banded aligner for the given scoring function.
    ///
    /// - `k`: k-mer length used in constructing the band
    /// - `w`: width of the band
    #[new]
    fn new(scoring: &Scoring, k: usize, w: usize) -> Self {
        BandedAligner {
            inner: BandedAlignerRust::with_scoring(scoring.inner.clone(), k, w),
        }
    }

    /// Global alignment of x against y (x is the query, y the reference).
    #[pyo3(name = "global_")]
    fn global(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.global(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }

    /// Semiglobal alignment of x against y (x is global, y is local).
    #[pyo3(name = "semiglobal")]
    fn semiglobal(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.semiglobal(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }

    /// Local alignment of x against y.
    fn local(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.local(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }

    /// Custom alignment with the clip penalties from the scoring function.
    fn custom(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<u8>,
        y: PyBuffer<u8>,
    ) -> PyResult<Alignment> {
        let x = buffer_to_vec(py, &x)?;
        let y = buffer_to_vec(py, &y)?;
        let inner = self.inner.custom(x.as_slice(), y.as_slice());
        Ok(Alignment::new(inner, x, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bio::alignment::pairwise::MIN_SCORE;

    #[test]
    fn scoring_defaults_to_min_score() {
        let s = Scoring::new(-5, -1, 1, -1, None, None, None, None).unwrap();
        assert_eq!(s.inner.xclip_prefix, MIN_SCORE);
        assert_eq!(s.inner.yclip_suffix, MIN_SCORE);
    }

    #[test]
    fn scoring_rejects_positive_gap_open() {
        assert!(Scoring::new(1, -1, 1, -1, None, None, None, None).is_err());
    }
}
