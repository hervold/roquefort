// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Position-specific scoring matrices (PSSM / PWM): DNA and protein motifs.
//!
//! Backed by `bio::pattern_matching::pssm`.

use pyo3::exceptions::{PyValueError};
use pyo3::prelude::*;

use bio::pattern_matching::pssm::{DNAMotif as DNAMotifInner, ProtMotif as ProtMotifInner, ScoredPos as ScoredPosInner};
use bio::pattern_matching::pssm::Motif as _;

use crate::seq::{Echo, Seq};

fn motif_err(e: bio::pattern_matching::pssm::Error) -> PyErr {
    PyErr::new::<PyValueError, _>(e.to_string())
}

/// A motif score and location of a match.
#[pyclass(name = "ScoredPos", module = "roquefort")]
#[derive(Clone)]
pub struct ScoredPos {
    inner: ScoredPosInner,
}

#[pymethods]
impl ScoredPos {
    /// Start position of the best match in the query sequence.
    #[getter]
    fn loc(&self) -> usize {
        self.inner.loc
    }

    /// Normalized score in ``[0, 1]`` (0 = worst, 1 = best).
    #[getter]
    fn sum(&self) -> f32 {
        self.inner.sum
    }

    /// Per-position scores (log-odds) of the best match.
    #[getter]
    fn scores(&self) -> Vec<f32> {
        self.inner.scores.clone()
    }

    fn __repr__(&self) -> String {
        format!("ScoredPos(loc={}, sum={:.4})", self.inner.loc, self.inner.sum)
    }
}

/// A DNA position-specific scoring matrix.
///
/// Build with `DNAMotif.from_seqs(seqs, pseudos=None)`.
#[pyclass(name = "DNAMotif", module = "roquefort")]
#[derive(Clone)]
pub struct DNAMotif {
    inner: DNAMotifInner,
    echo: Echo,
}

#[pymethods]
impl DNAMotif {
    /// Build a motif from a list of sequences.
    ///
    /// Arguments
    /// ————————
    /// seqs : list[bytes]
    ///     Sequences used to build the motif. All sequences must be the same
    ///     length and contain only A, T, G, C and the IUPAC ambiguous codes
    ///     (M, R, W, S, Y, K, V, H, D, B, N) or ``0``.
    /// pseudos : list[float], optional
    ///     Pseudocount for each monomer (4 values). Defaults to 0.5.
    #[staticmethod]
    #[pyo3(signature = (seqs, pseudos=None))]
    fn from_seqs(seqs: Vec<Seq>, pseudos: Option<Vec<f32>>) -> PyResult<Self> {
        let echo = if seqs.iter().all(|s| s.echo == Echo::Str) {
            Echo::Str
        } else {
            Echo::Bytes
        };
        let seqs: Vec<Vec<u8>> = seqs.iter().map(|s| s.bytes.clone()).collect();
        let inner = DNAMotifInner::from_seqs(&seqs, pseudos.as_deref())
            .map_err(motif_err)?;
        Ok(DNAMotif { inner, echo })
    }

    /// Motif length in nucleotides.
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// The weight matrix as a nested list (rows = positions, cols = A/T/G/C).
    fn scores(&self) -> Vec<Vec<f32>> {
        self.inner
            .get_scores()
            .rows()
            .into_iter()
            .map(|r| r.iter().copied().collect())
            .collect()
    }

    /// Sum of the "worst" base at each position (before normalization).
    #[getter]
    fn min_score(&self) -> f32 {
        self.inner.get_min_score()
    }

    /// Sum of the "best" base at each position (before normalization).
    #[getter]
    fn max_score(&self) -> f32 {
        self.inner.get_max_score()
    }

    /// Information content of the motif (bits).
    fn info_content(&self) -> f32 {
        self.inner.info_content()
    }

    /// Degenerate consensus sequence as bytes (IUPAC codes).
    fn degenerate_consensus<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Seq {
            bytes: self.inner.degenerate_consensus(),
            echo: self.echo,
        }
        .to_py(py)
    }

    /// Score a query sequence.
    ///
    /// Arguments
    /// ————————
    /// seq : bytes
    ///     Query sequence.
    ///
    /// Returns
    /// -------
    /// ScoredPos
    ///     Best-match position, normalized score and per-position scores.
    fn score(&self, seq: Seq) -> PyResult<ScoredPos> {
        let pos = self
            .inner
            .score(seq.bytes.as_slice())
            .map_err(motif_err)?;
        Ok(ScoredPos { inner: pos })
    }

    fn __repr__(&self) -> String {
        format!("DNAMotif(len={})", self.inner.len())
    }
}

/// A protein position-specific scoring matrix.
///
/// Build with `ProtMotif.from_seqs(seqs, pseudos=None)`.
#[pyclass(name = "ProtMotif", module = "roquefort")]
#[derive(Clone)]
pub struct ProtMotif {
    inner: ProtMotifInner,
    echo: Echo,
}

fn valid_protein_mono(m: u8) -> bool {
    // Mirrors rust-bio's lookup table: the 20 standard single-letter codes
    // (upper- and lowercase) plus the ambiguous 'X' (uniform). rust-bio's
    // `incr` panics on anything else (it indexes by 255), so validate here.
    matches!(m,
        b'A' | b'R' | b'N' | b'D' | b'C' | b'E' | b'Q' | b'G' | b'H' | b'I'
        | b'L' | b'K' | b'M' | b'F' | b'P' | b'S' | b'T' | b'W' | b'Y' | b'V' | b'X'
        | b'a' | b'r' | b'n' | b'd' | b'c' | b'e' | b'q' | b'g' | b'h' | b'i'
        | b'l' | b'k' | b'm' | b'f' | b'p' | b's' | b't' | b'w' | b'y' | b'v')
}

#[pymethods]
impl ProtMotif {
    /// Build a motif from a list of sequences.
    ///
    /// Arguments
    /// ————————
    /// seqs : list[bytes]
    ///     Sequences used to build the motif. All sequences must be the same
    ///     length and contain only single-letter amino-acid codes (upper- or
    ///     lowercase) and the ambiguous code 'X'.
    /// pseudos : list[float], optional
    ///     Pseudocount for each monomer (20 values). Defaults to 0.5.
    #[staticmethod]
    #[pyo3(signature = (seqs, pseudos=None))]
    fn from_seqs(seqs: Vec<Seq>, pseudos: Option<Vec<f32>>) -> PyResult<Self> {
        let echo = if seqs.iter().all(|s| s.echo == Echo::Str) {
            Echo::Str
        } else {
            Echo::Bytes
        };
        let seqs: Vec<Vec<u8>> = seqs.iter().map(|s| s.bytes.clone()).collect();
        for seq in &seqs {
            for &m in seq {
                if !valid_protein_mono(m) {
                    return Err(PyErr::new::<PyValueError, _>(format!(
                        "invalid amino-acid code: {}",
                        m as char
                    )));
                }
            }
        }
        let inner = ProtMotifInner::from_seqs(&seqs, pseudos.as_deref())
            .map_err(motif_err)?;
        Ok(ProtMotif { inner, echo })
    }

    /// Motif length in residues.
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// The weight matrix as a nested list (rows = positions, cols = 20 aa).
    fn scores(&self) -> Vec<Vec<f32>> {
        self.inner
            .get_scores()
            .rows()
            .into_iter()
            .map(|r| r.iter().copied().collect())
            .collect()
    }

    /// Sum of the "worst" residue at each position.
    #[getter]
    fn min_score(&self) -> f32 {
        self.inner.get_min_score()
    }

    /// Sum of the "best" residue at each position.
    #[getter]
    fn max_score(&self) -> f32 {
        self.inner.get_max_score()
    }

    /// Information content of the motif (bits).
    fn info_content(&self) -> f32 {
        self.inner.info_content()
    }

    /// Degenerate consensus sequence as bytes (single-letter codes).
    fn degenerate_consensus<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Seq {
            bytes: self.inner.degenerate_consensus(),
            echo: self.echo,
        }
        .to_py(py)
    }

    /// Score a query sequence.
    ///
    /// Arguments
    /// ————————
    /// seq : bytes
    ///     Query sequence.
    ///
    /// Returns
    /// -------
    /// ScoredPos
    ///     Best-match position, normalized score and per-position scores.
    fn score(&self, seq: Seq) -> PyResult<ScoredPos> {
        let pos = self
            .inner
            .score(seq.bytes.as_slice())
            .map_err(motif_err)?;
        Ok(ScoredPos { inner: pos })
    }

    fn __repr__(&self) -> String {
        format!("ProtMotif(len={})", self.inner.len())
    }
}
