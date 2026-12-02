// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Sequence analysis: GC content, open reading frames and melting temperature.
//!
//! Backed by `bio::seq_analysis`.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use bio::seq_analysis::gc::{gc3_content as gc3_content_inner, gc_content as gc_content_inner};
use bio::seq_analysis::melting_temp::{DeTable, NnTable, TmNnParams as TmNnParamsInner, tm_nn as tm_nn_inner};
use bio::seq_analysis::orf::{Finder, Orf as OrfInner};

use crate::pattern_matching::buffer_to_vec;

// ---------------------------------------------------------------------------
// GC content
// ---------------------------------------------------------------------------

/// Return the GC content (ratio of G+C bases to total length) of *sequence*.
///
/// Arguments
/// ---------
/// sequence : bytes
///     DNA/RNA sequence (ASCII).
///
/// Returns
/// -------
/// float
///     GC content in ``[0, 1]``. Returns ``0.0`` for an empty sequence.
#[pyfunction]
pub fn gc_content(py: Python<'_>, sequence: PyBuffer<u8>) -> PyResult<f32> {
    let sequence = buffer_to_vec(py, &sequence)?;
    Ok(gc_content_inner(sequence))
}

/// Return the GC content of the third codon position (positions 3, 6, 9, ...).
///
/// Arguments
/// ---------
/// sequence : bytes
///     DNA/RNA sequence (ASCII).
///
/// Returns
/// -------
/// float
///     GC content in ``[0, 1]``. Returns ``0.0`` if there is no third codon
///     position.
#[pyfunction]
pub fn gc3_content(py: Python<'_>, sequence: PyBuffer<u8>) -> PyResult<f32> {
    let sequence = buffer_to_vec(py, &sequence)?;
    Ok(gc3_content_inner(sequence))
}

// ---------------------------------------------------------------------------
// Melting temperature
// ---------------------------------------------------------------------------

/// Nearest-neighbor thermodynamic table.
#[pyclass(name = "NnTable", module = "roquefort")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NnTablePy {
    /// DNA_NN1 (Breslauer et al. 1986).
    DnaNn1,
    /// DNA_NN2 (Sugimoto et al. 1996).
    DnaNn2,
    /// DNA_NN3 (Allawi & SantaLucia 1997) — default.
    DnaNn3,
    /// DNA_NN4 (SantaLucia & Hicks 2004).
    DnaNn4,
    /// RNA_NN1 (Freier et al. 1986).
    RnaNn1,
    /// RNA_NN2 (Xia et al. 1998).
    RnaNn2,
    /// RNA_NN3 (Chen et al. 2012).
    RnaNn3,
    /// RNA-DNA_NN1 (Sugimoto et al. 1995).
    RnaDnaNn1,
}

impl From<NnTablePy> for NnTable {
    fn from(t: NnTablePy) -> Self {
        match t {
            NnTablePy::DnaNn1 => NnTable::DnaNn1,
            NnTablePy::DnaNn2 => NnTable::DnaNn2,
            NnTablePy::DnaNn3 => NnTable::DnaNn3,
            NnTablePy::DnaNn4 => NnTable::DnaNn4,
            NnTablePy::RnaNn1 => NnTable::RnaNn1,
            NnTablePy::RnaNn2 => NnTable::RnaNn2,
            NnTablePy::RnaNn3 => NnTable::RnaNn3,
            NnTablePy::RnaDnaNn1 => NnTable::RnaDnaNn1,
        }
    }
}

impl NnTablePy {
    fn parse(s: &str) -> PyResult<Self> {
        match s {
            "dna_nn1" | "DNA_NN1" | "DnaNn1" => Ok(NnTablePy::DnaNn1),
            "dna_nn2" | "DNA_NN2" | "DnaNn2" => Ok(NnTablePy::DnaNn2),
            "dna_nn3" | "DNA_NN3" | "DnaNn3" => Ok(NnTablePy::DnaNn3),
            "dna_nn4" | "DNA_NN4" | "DnaNn4" => Ok(NnTablePy::DnaNn4),
            "rna_nn1" | "RNA_NN1" | "RnaNn1" => Ok(NnTablePy::RnaNn1),
            "rna_nn2" | "RNA_NN2" | "RnaNn2" => Ok(NnTablePy::RnaNn2),
            "rna_nn3" | "RNA_NN3" | "RnaNn3" => Ok(NnTablePy::RnaNn3),
            "rna_dna_nn1" | "RNA_DNA_NN1" | "RnaDnaNn1" => Ok(NnTablePy::RnaDnaNn1),
            _ => Err(PyErr::new::<PyValueError, _>(format!(
                "unknown nearest-neighbor table: {:?}",
                s
            ))),
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            NnTablePy::DnaNn1 => "dna_nn1",
            NnTablePy::DnaNn2 => "dna_nn2",
            NnTablePy::DnaNn3 => "dna_nn3",
            NnTablePy::DnaNn4 => "dna_nn4",
            NnTablePy::RnaNn1 => "rna_nn1",
            NnTablePy::RnaNn2 => "rna_nn2",
            NnTablePy::RnaNn3 => "rna_nn3",
            NnTablePy::RnaDnaNn1 => "rna_dna_nn1",
        }
    }
}

#[pymethods]
impl NnTablePy {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        NnTablePy::parse(name)
    }

    fn __repr__(&self) -> String {
        format!("NnTable({:?})", self.as_str())
    }

    fn __str__(&self) -> String {
        self.as_str().to_string()
    }
}

/// Dangling-end thermodynamic table.
#[pyclass(name = "DeTable", module = "roquefort")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeTablePy {
    /// DNA dangling ends (Bommarito et al.).
    DnaDe1,
    /// RNA dangling ends (Turner & Mathews).
    RnaDe1,
}

impl From<DeTablePy> for DeTable {
    fn from(t: DeTablePy) -> Self {
        match t {
            DeTablePy::DnaDe1 => DeTable::DnaDe1,
            DeTablePy::RnaDe1 => DeTable::RnaDe1,
        }
    }
}

impl DeTablePy {
    fn parse(s: &str) -> PyResult<Self> {
        match s {
            "dna_de1" | "DNA_DE1" | "DnaDe1" => Ok(DeTablePy::DnaDe1),
            "rna_de1" | "RNA_DE1" | "RnaDe1" => Ok(DeTablePy::RnaDe1),
            _ => Err(PyErr::new::<PyValueError, _>(format!(
                "unknown dangling-end table: {:?}",
                s
            ))),
        }
    }

    fn as_str(&self) -> &'static str {
        match self {
            DeTablePy::DnaDe1 => "dna_de1",
            DeTablePy::RnaDe1 => "rna_de1",
        }
    }
}

#[pymethods]
impl DeTablePy {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        DeTablePy::parse(name)
    }

    fn __repr__(&self) -> String {
        format!("DeTable({:?})", self.as_str())
    }

    fn __str__(&self) -> String {
        self.as_str().to_string()
    }
}

impl TmNnParams {
    fn default_params() -> Self {
        Self {
            strict: true,
            shift: 0,
            dnac1: 25.0,
            dnac2: 25.0,
            selfcomp: false,
            na: 50.0,
            k: 0.0,
            tris: 0.0,
            mg: 0.0,
            dntps: 0.0,
            saltcorr: 5,
            nn_table: NnTablePy::DnaNn3,
            de_table: DeTablePy::DnaDe1,
        }
    }
}

/// Parameters for nearest-neighbor melting-temperature calculation.
///
/// The defaults match rust-bio / Biopython's ``Tm_NN``: DNA_NN3 table, DNA
/// dangling ends, Na = 50 mM, dnac1 = dnac2 = 25 nM, salt correction method 5.
#[pyclass(name = "TmNnParams", module = "roquefort")]
#[derive(Clone)]
pub struct TmNnParams {
    strict: bool,
    shift: i32,
    dnac1: f64,
    dnac2: f64,
    selfcomp: bool,
    na: f64,
    k: f64,
    tris: f64,
    mg: f64,
    dntps: f64,
    saltcorr: u8,
    nn_table: NnTablePy,
    de_table: DeTablePy,
}

#[pymethods]
impl TmNnParams {
    #[new]
    #[pyo3(signature = (dnac1=25.0, dnac2=25.0, selfcomp=false, na=50.0, k=0.0, tris=0.0, mg=0.0, dntps=0.0, saltcorr=5, nn_table=None, de_table=None, strict=true, shift=0))]
    fn new(
        dnac1: f64,
        dnac2: f64,
        selfcomp: bool,
        na: f64,
        k: f64,
        tris: f64,
        mg: f64,
        dntps: f64,
        saltcorr: u8,
        nn_table: Option<&str>,
        de_table: Option<&str>,
        strict: bool,
        shift: i32,
    ) -> PyResult<Self> {
        let nn_table = match nn_table {
            Some(s) => NnTablePy::parse(s)?,
            None => NnTablePy::DnaNn3,
        };
        let de_table = match de_table {
            Some(s) => DeTablePy::parse(s)?,
            None => DeTablePy::DnaDe1,
        };
        Ok(TmNnParams {
            strict,
            shift,
            dnac1,
            dnac2,
            selfcomp,
            na,
            k,
            tris,
            mg,
            dntps,
            saltcorr,
            nn_table,
            de_table,
        })
    }

    #[getter]
    fn strict(&self) -> bool {
        self.strict
    }

    #[getter]
    fn shift(&self) -> i32 {
        self.shift
    }

    #[getter]
    fn dnac1(&self) -> f64 {
        self.dnac1
    }

    #[getter]
    fn dnac2(&self) -> f64 {
        self.dnac2
    }

    #[getter]
    fn selfcomp(&self) -> bool {
        self.selfcomp
    }

    #[getter]
    fn na(&self) -> f64 {
        self.na
    }

    #[getter]
    fn k(&self) -> f64 {
        self.k
    }

    #[getter]
    fn tris(&self) -> f64 {
        self.tris
    }

    #[getter]
    fn mg(&self) -> f64 {
        self.mg
    }

    #[getter]
    fn dntps(&self) -> f64 {
        self.dntps
    }

    #[getter]
    fn saltcorr(&self) -> u8 {
        self.saltcorr
    }

    #[getter]
    fn nn_table(&self) -> &'static str {
        self.nn_table.as_str()
    }

    #[getter]
    fn de_table(&self) -> &'static str {
        self.de_table.as_str()
    }

    #[setter]
    fn set_strict(&mut self, v: bool) {
        self.strict = v;
    }

    #[setter]
    fn set_shift(&mut self, v: i32) {
        self.shift = v;
    }

    #[setter]
    fn set_dnac1(&mut self, v: f64) {
        self.dnac1 = v;
    }

    #[setter]
    fn set_dnac2(&mut self, v: f64) {
        self.dnac2 = v;
    }

    #[setter]
    fn set_selfcomp(&mut self, v: bool) {
        self.selfcomp = v;
    }

    #[setter]
    fn set_na(&mut self, v: f64) {
        self.na = v;
    }

    #[setter]
    fn set_k(&mut self, v: f64) {
        self.k = v;
    }

    #[setter]
    fn set_tris(&mut self, v: f64) {
        self.tris = v;
    }

    #[setter]
    fn set_mg(&mut self, v: f64) {
        self.mg = v;
    }

    #[setter]
    fn set_dntps(&mut self, v: f64) {
        self.dntps = v;
    }

    #[setter]
    fn set_saltcorr(&mut self, v: u8) {
        self.saltcorr = v;
    }

    #[setter]
    fn set_nn_table(&mut self, v: &str) -> PyResult<()> {
        self.nn_table = NnTablePy::parse(v)?;
        Ok(())
    }

    #[setter]
    fn set_de_table(&mut self, v: &str) -> PyResult<()> {
        self.de_table = DeTablePy::parse(v)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "TmNnParams(dnac1={}, dnac2={}, selfcomp={}, na={}, k={}, tris={}, mg={}, dntps={}, saltcorr={}, nn_table={:?}, de_table={:?}, strict={}, shift={})",
            self.dnac1,
            self.dnac2,
            self.selfcomp,
            self.na,
            self.k,
            self.tris,
            self.mg,
            self.dntps,
            self.saltcorr,
            self.nn_table.as_str(),
            self.de_table.as_str(),
            self.strict,
            self.shift
        )
    }
}

impl From<&TmNnParams> for TmNnParamsInner {
    fn from(p: &TmNnParams) -> Self {
        TmNnParamsInner {
            strict: p.strict,
            shift: p.shift,
            dnac1: p.dnac1,
            dnac2: p.dnac2,
            selfcomp: p.selfcomp,
            na: p.na,
            k: p.k,
            tris: p.tris,
            mg: p.mg,
            dntps: p.dntps,
            saltcorr: p.saltcorr,
            nn_table: p.nn_table.into(),
            de_table: p.de_table.into(),
        }
    }
}

/// Calculate the melting temperature of a sequence using nearest-neighbor
/// thermodynamics (port of Biopython's ``Bio.SeqUtils.MeltingTemp.Tm_NN``).
///
/// Arguments
/// ---------
/// sequence : bytes
///     DNA/RNA sequence (single-stranded). For RNA/DNA hybridizations it must
///     be the RNA strand expressed with ``T`` rather than ``U``.
/// c_sequence : bytes, optional
///     Complement / hybridisation partner in 3'→5' direction. When omitted,
///     the perfect complement is used.
/// params : TmNnParams, optional
///     Thermodynamic parameters. Defaults match Biopython (DNA_NN3, DNA
///     dangling ends, Na=50 mM, dnac1=dnac2=25 nM, salt correction 5).
///
/// Returns
/// -------
/// float
///     Melting temperature in degrees Celsius.
///
/// Raises
/// ------
/// ValueError
///     If the sequence is empty or no thermodynamic data is available.
#[pyfunction]
#[pyo3(signature = (sequence, c_sequence=None, params=None))]
pub fn tm_nn(
    py: Python<'_>,
    sequence: PyBuffer<u8>,
    c_sequence: Option<PyBuffer<u8>>,
    params: Option<&TmNnParams>,
) -> PyResult<f64> {
    let sequence = buffer_to_vec(py, &sequence)?;
    let c_sequence = match c_sequence {
        Some(cs) => Some(buffer_to_vec(py, &cs)?),
        None => None,
    };
    let params = params.map(|p| p.clone()).unwrap_or_else(TmNnParams::default_params);
    let inner: TmNnParamsInner = (&params).into();
    let result = tm_nn_inner(&sequence, c_sequence.as_deref(), inner);
    match result {
        Ok(tm) => Ok(tm),
        Err(e) => Err(PyErr::new::<PyValueError, _>(e)),
    }
}

// ---------------------------------------------------------------------------
// ORF finder
// ---------------------------------------------------------------------------

/// An open reading frame found in a sequence.
#[pyclass(name = "Orf", module = "roquefort")]
#[derive(Clone)]
pub struct Orf {
    inner: OrfInner,
}

#[pymethods]
impl Orf {
    #[getter]
    fn start(&self) -> usize {
        self.inner.start
    }

    #[getter]
    fn end(&self) -> usize {
        self.inner.end
    }

    /// Reading frame offset (0, 1 or 2).
    #[getter]
    fn offset(&self) -> i8 {
        self.inner.offset
    }

    /// Length of the ORF in nucleotides.
    fn length(&self) -> usize {
        self.inner.end - self.inner.start
    }

    /// The ORF sequence as bytes (slice of *sequence*).
    fn sequence(&self, py: Python<'_>, sequence: PyBuffer<u8>) -> PyResult<Vec<u8>> {
        let sequence = buffer_to_vec(py, &sequence)?;
        if self.inner.end > sequence.len() || self.inner.start > self.inner.end {
            return Err(PyErr::new::<PyValueError, _>(
                "ORF is out of range for the given sequence",
            ));
        }
        Ok(sequence[self.inner.start..self.inner.end].to_vec())
    }

    fn __repr__(&self) -> String {
        format!(
            "Orf(start={}, end={}, offset={})",
            self.inner.start, self.inner.end, self.inner.offset
        )
    }

    fn __eq__(&self, other: &Orf) -> bool {
        self.inner == other.inner
    }
}

/// ORF finder.
///
/// Construct with start and stop codons (3-letter strings, e.g. ``["ATG"]``)
/// and a minimum ORF length in nucleotides.
#[pyclass(name = "OrfFinder", module = "roquefort")]
pub struct OrfFinder {
    inner: Finder,
}

fn codon_bytes(codons: Vec<String>, kind: &str) -> PyResult<Vec<[u8; 3]>> {
    let mut out = Vec::with_capacity(codons.len());
    for c in &codons {
        let b = c.as_bytes();
        if b.len() != 3 {
            return Err(PyErr::new::<PyValueError, _>(format!(
                "{} codon must be 3 characters: {:?}",
                kind, c
            )));
        }
        out.push([b[0], b[1], b[2]]);
    }
    Ok(out)
}

#[pymethods]
impl OrfFinder {
    #[new]
    fn new(start_codons: Vec<String>, stop_codons: Vec<String>, min_len: usize) -> PyResult<Self> {
        if start_codons.is_empty() {
            return Err(PyErr::new::<PyValueError, _>("start_codons must not be empty"));
        }
        if stop_codons.is_empty() {
            return Err(PyErr::new::<PyValueError, _>("stop_codons must not be empty"));
        }
        let start = codon_bytes(start_codons, "start")?;
        let stop = codon_bytes(stop_codons, "stop")?;
        let start_refs: Vec<&[u8; 3]> = start.iter().collect();
        let stop_refs: Vec<&[u8; 3]> = stop.iter().collect();
        Ok(OrfFinder {
            inner: Finder::new(start_refs, stop_refs, min_len),
        })
    }

    /// Find all ORFs in *sequence* (forward strand).
    ///
    /// For reverse-strand ORFs, pass the reverse complement of the sequence.
    ///
    /// Arguments
    /// ---------
    /// sequence : bytes
    ///     DNA/RNA sequence to search.
    ///
    /// Returns
    /// -------
    /// list[Orf]
    fn find_all(&self, py: Python<'_>, sequence: PyBuffer<u8>) -> PyResult<Vec<Orf>> {
        let sequence = buffer_to_vec(py, &sequence)?;
        Ok(self
            .inner
            .find_all(sequence.as_slice())
            .map(|o| Orf { inner: o })
            .collect())
    }

    fn __repr__(&self) -> String {
        "OrfFinder(...)".to_string()
    }
}
