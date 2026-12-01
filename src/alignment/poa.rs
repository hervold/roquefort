// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio partial-order aligner.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

use crate::alignment::Scoring;
use crate::errors::err;
use crate::pattern_matching::buffer_to_vec;

use bio::alignment::poa::{Alignment as RustPoaAlignment, Aligner as RustPoaAligner};
use bio::alignment::pairwise::MatchParams;

/// Mirror of rust-bio's private `Alignment::operations` field.
///
/// rust-bio's `Alignment` struct keeps `operations` private, so the wrapper
/// cannot read it directly. The derived `Serialize` impl on `Alignment` is
/// public, so we serialize the alignment to JSON and deserialize into this
/// mirror type. This mirrors the Rust test expectations exactly, at the cost
/// of a small JSON round trip per `.operations` access.
#[derive(serde::Deserialize)]
struct PoaAlignmentMirror {
    operations: Vec<PoaOperationMirror>,
}

#[derive(serde::Deserialize)]
enum PoaOperationMirror {
    Match(Option<(usize, usize)>),
    Del(Option<(usize, usize)>),
    Ins(Option<usize>),
    Xclip(usize),
    Yclip(usize, usize),
}

fn operations_of(inner: &RustPoaAlignment) -> Vec<(&'static str, Option<Vec<usize>>)> {
    let json = serde_json::to_string(inner).expect("serializing POA alignment");
    let mirror: PoaAlignmentMirror =
        serde_json::from_str(&json).expect("deserializing POA alignment");
    mirror
        .operations
        .iter()
        .map(|op| match op {
            PoaOperationMirror::Match(Some((i, j))) => ("match", Some(vec![*i, *j])),
            PoaOperationMirror::Match(None) => ("match", None),
            PoaOperationMirror::Del(Some((i, j))) => ("del", Some(vec![*i, *j])),
            PoaOperationMirror::Del(None) => ("del", None),
            PoaOperationMirror::Ins(Some(i)) => ("ins", Some(vec![*i])),
            PoaOperationMirror::Ins(None) => ("ins", None),
            PoaOperationMirror::Xclip(n) => ("xclip", Some(vec![*n])),
            PoaOperationMirror::Yclip(to, from) => ("yclip", Some(vec![*to, *from])),
        })
        .collect()
}

/// A partial-order alignment result.
///
/// The `operations` list is a list of `(tag, payload)` tuples where `tag` is
/// one of `"match"`, `"del"`, `"ins"`, `"xclip"`, `"yclip"` and `payload` is
/// either `None` or a list of `usize`:
/// - `"match"` / `"del"`: `[i, j]` (the reference node and query index) or `None`
/// - `"ins"`: `[i]` (the query index) or `None`
/// - `"xclip"`: `[n]` (the clipped length)
/// - `"yclip"`: `[to, from]` (the clipped length and the destination)
#[pyclass(name = "PoaAlignment", module = "roquefort")]
pub struct PoaAlignment {
    inner: RustPoaAlignment,
}

#[pymethods]
impl PoaAlignment {
    /// Smith-Waterman alignment score.
    #[getter]
    fn score(&self) -> i32 {
        self.inner.score
    }

    /// The alignment operations.
    ///
    /// Serialized through rust-bio's public `Serialize` impl (the
    /// `operations` field is private upstream), so each access performs a
    /// small JSON round trip.
    #[getter]
    fn operations(&self) -> Vec<(&'static str, Option<Vec<usize>>)> {
        operations_of(&self.inner)
    }

    fn __eq__(&self, other: &PoaAlignment) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        // rust-bio's `Alignment` derives `Hash`; the derived impl hashes
        // `score` and `operations`, which is exactly what we want here.
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        format!("PoaAlignment(score={})", self.inner.score)
    }
}

/// A partial-order aligner (POA).
///
/// Builds a POA graph from a reference sequence, then aligns queries against
/// it with `global` / `semiglobal` / `local` / `custom` / `global_banded`.
/// The aligner is chainable: `.global(q).add_to_graph().global(q2)`.
#[pyclass(name = "POAAligner", module = "roquefort")]
pub struct POAAligner {
    inner: RustPoaAligner<MatchParams>,
    /// The reference plus all queries added to the graph so far.
    sequences: Vec<Vec<u8>>,
    /// The last query aligned but not yet added to the graph.
    pending_query: Option<Vec<u8>>,
}

impl POAAligner {
    fn align_and_track(
        slf: &mut PyRefMut<'_, Self>,
        query: Vec<u8>,
        f: impl FnOnce(&mut RustPoaAligner<MatchParams>, &[u8]),
    ) {
        f(&mut slf.inner, query.as_slice());
        slf.pending_query = Some(query);
    }
}

#[pymethods]
impl POAAligner {
    /// Create a new POA aligner for the given reference sequence.
    #[new]
    fn new(
        py: Python<'_>,
        scoring: &Scoring,
        reference: PyBuffer<u8>,
    ) -> PyResult<Self> {
        let reference = buffer_to_vec(py, &reference)?;
        if reference.is_empty() {
            return err("reference cannot be empty");
        }
        Ok(POAAligner {
            inner: RustPoaAligner::new(scoring.inner.clone(), reference.as_slice()),
            sequences: vec![reference],
            pending_query: None,
        })
    }

    /// Globally align a query against the graph.
    #[pyo3(name = "global_")]
    fn global<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        query: PyBuffer<u8>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let query = buffer_to_vec(py, &query)?;
        Self::align_and_track(&mut slf, query, |inner, q| {
            let _ = inner.global(q);
        });
        Ok(slf)
    }

    /// Semi-globally align a query against the graph.
    #[pyo3(name = "semiglobal")]
    fn semiglobal<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        query: PyBuffer<u8>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let query = buffer_to_vec(py, &query)?;
        Self::align_and_track(&mut slf, query, |inner, q| {
            let _ = inner.semiglobal(q);
        });
        Ok(slf)
    }

    /// Locally align a query against the graph.
    fn local<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        query: PyBuffer<u8>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let query = buffer_to_vec(py, &query)?;
        Self::align_and_track(&mut slf, query, |inner, q| {
            let _ = inner.local(q);
        });
        Ok(slf)
    }

    /// Custom align a query against the graph (with the clip penalties from
    /// the scoring function).
    fn custom<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        query: PyBuffer<u8>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let query = buffer_to_vec(py, &query)?;
        Self::align_and_track(&mut slf, query, |inner, q| {
            let _ = inner.custom(q);
        });
        Ok(slf)
    }

    /// Globally align a query against the graph with a band around the
    /// previous optimal score for speed.
    #[pyo3(name = "global_banded")]
    fn global_banded<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        query: PyBuffer<u8>,
        bandwidth: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let query = buffer_to_vec(py, &query)?;
        Self::align_and_track(&mut slf, query, |inner, q| {
            let _ = inner.global_banded(q, bandwidth);
        });
        Ok(slf)
    }

    /// Add the last alignment to the graph.
    ///
    /// Must be called after an alignment (`global_`, `semiglobal`, `local`,
    /// `custom` or `global_banded`) and before another alignment. Raises
    /// `ValueError` if called without a pending alignment.
    #[pyo3(name = "add_to_graph")]
    fn add_to_graph<'py>(mut slf: PyRefMut<'py, Self>) -> PyResult<PyRefMut<'py, Self>> {
        let query = slf.pending_query.take().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "add_to_graph() called without a preceding alignment",
            )
        })?;
        let _ = slf.inner.add_to_graph();
        slf.sequences.push(query);
        Ok(slf)
    }

    /// The alignment of the last query against the graph.
    fn alignment(&self) -> PoaAlignment {
        PoaAlignment {
            inner: self.inner.alignment(),
        }
    }

    /// The consensus sequence generated from the POA graph.
    fn consensus(&self) -> Vec<u8> {
        self.inner.consensus()
    }

    /// The POA graph as a DOT string.
    fn graph_dot(&self) -> String {
        use petgraph::dot::Dot;
        let g = self.inner.graph().map(|_, n| (*n) as char, |_, e| *e);
        format!("{:?}", Dot::new(&g))
    }

    /// Pretty-formatted consensus + sequences (`ncol` columns per block).
    fn pretty(&self, ncol: usize) -> String {
        let consensus = self.inner.consensus();
        let seqs: Vec<&[u8]> = self.sequences.iter().map(|s| s.as_slice()).collect();
        self.inner.alignment().pretty(
            consensus.as_slice(),
            seqs,
            self.inner.graph(),
            ncol,
        )
    }
}
