// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio BEDPE IO module.

use pyo3::prelude::*;

use super::{parse_path, parse_source, py_err, source_reader, Source};
use crate::errors::err;

/// A BEDPE record.
#[pyclass(name = "BedpeRecord", module = "roquefort")]
#[derive(Clone, Debug)]
pub struct BedpeRecord {
    inner: bio::io::bedpe::Record,
}

impl BedpeRecord {
    pub(crate) fn to_rust(&self) -> bio::io::bedpe::Record {
        self.inner.clone()
    }
}

fn raw_strand(s: Option<&str>) -> Option<String> {
    s.filter(|s| !s.is_empty()).map(|s| s.to_owned())
}

fn read_aux(inner: &bio::io::bedpe::Record) -> Vec<String> {
    let mut out = Vec::new();
    for i in 6.. {
        match inner.aux(i) {
            Some(s) => out.push(s.to_owned()),
            None => break,
        }
    }
    out
}

#[pymethods]
impl BedpeRecord {
    /// Create a new BEDPE record. `aux` is the raw auxiliary field list
    /// (name, score, strand1, strand2, ...); if given it is used as-is and
    /// `name`/`score`/`strand1`/`strand2` must be `None`.
    #[new]
    #[pyo3(signature = (chrom1 = String::new(), start1 = 0, end1 = 0, chrom2 = String::new(), start2 = 0, end2 = 0, name = None, score = None, strand1 = None, strand2 = None, aux = None))]
    fn new(
        chrom1: String,
        start1: u64,
        end1: u64,
        chrom2: String,
        start2: u64,
        end2: u64,
        name: Option<String>,
        score: Option<String>,
        strand1: Option<String>,
        strand2: Option<String>,
        aux: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if aux.is_some()
            && (name.is_some()
                || score.is_some()
                || strand1.is_some()
                || strand2.is_some())
        {
            return err("aux cannot be combined with name/score/strand1/strand2");
        }
        let mut inner = bio::io::bedpe::Record::new();
        inner.set_chrom1(&chrom1);
        *inner.start1_mut() = start1;
        *inner.end1_mut() = end1;
        inner.set_chrom2(&chrom2);
        *inner.start2_mut() = start2;
        *inner.end2_mut() = end2;
        match aux {
            Some(fields) => {
                for field in fields {
                    inner.push_aux(&field);
                }
            }
            None => {
                if let Some(name) = name {
                    inner.set_name(&name);
                }
                if let Some(score) = score {
                    inner.set_score(&score);
                }
                if let Some(strand1) = strand1 {
                    match strand1.as_str() {
                        "+" => inner.set_aux(8, "+"),
                        "-" => inner.set_aux(8, "-"),
                        "." => inner.set_aux(8, "."),
                        "?" => inner.set_aux(8, "?"),
                        other => {
                            return err(format!("strand1 must be '+', '-', '.', or '?', got {:?}", other))
                        }
                    }
                }
                if let Some(strand2) = strand2 {
                    match strand2.as_str() {
                        "+" => inner.set_aux(9, "+"),
                        "-" => inner.set_aux(9, "-"),
                        "." => inner.set_aux(9, "."),
                        "?" => inner.set_aux(9, "?"),
                        other => {
                            return err(format!("strand2 must be '+', '-', '.', or '?', got {:?}", other))
                        }
                    }
                }
            }
        }
        Ok(BedpeRecord { inner })
    }

    /// The chromosome of the first end.
    #[getter]
    fn chrom1(&self) -> String {
        self.inner.chrom1().to_owned()
    }

    /// The start position of the first end (0-based).
    #[getter]
    fn start1(&self) -> u64 {
        self.inner.start1()
    }

    /// The end position of the first end (0-based, not included).
    #[getter]
    fn end1(&self) -> u64 {
        self.inner.end1()
    }

    /// The chromosome of the second end.
    #[getter]
    fn chrom2(&self) -> String {
        self.inner.chrom2().to_owned()
    }

    /// The start position of the second end (0-based).
    #[getter]
    fn start2(&self) -> u64 {
        self.inner.start2()
    }

    /// The end position of the second end (0-based, not included).
    #[getter]
    fn end2(&self) -> u64 {
        self.inner.end2()
    }

    /// The name of the feature, or `None` if not present.
    #[getter]
    fn name(&self) -> Option<String> {
        self.inner.name().map(|n| n.to_owned())
    }

    /// The score of the feature, or `None` if not present.
    #[getter]
    fn score(&self) -> Option<String> {
        self.inner.score().map(|s| s.to_owned())
    }

    /// The strand of the first end: `"+"` or `"-"`, or `None` if not present.
    #[getter]
    fn strand1(&self) -> Option<String> {
        raw_strand(self.inner.aux(8))
    }

    /// The strand of the second end: `"+"` or `"-"`, or `None` if not present.
    #[getter]
    fn strand2(&self) -> Option<String> {
        raw_strand(self.inner.aux(9))
    }

    /// The raw auxiliary field list (name, score, strand1, strand2, ...).
    #[getter]
    fn aux(&self) -> Vec<String> {
        read_aux(&self.inner)
    }

    #[setter]
    fn set_chrom1(&mut self, chrom: String) -> PyResult<()> {
        self.inner.set_chrom1(&chrom);
        Ok(())
    }

    #[setter]
    fn set_chrom2(&mut self, chrom: String) -> PyResult<()> {
        self.inner.set_chrom2(&chrom);
        Ok(())
    }

    #[setter]
    fn set_start1(&mut self, start: u64) -> PyResult<()> {
        *self.inner.start1_mut() = start;
        Ok(())
    }

    #[setter]
    fn set_end1(&mut self, end: u64) -> PyResult<()> {
        *self.inner.end1_mut() = end;
        Ok(())
    }

    #[setter]
    fn set_start2(&mut self, start: u64) -> PyResult<()> {
        *self.inner.start2_mut() = start;
        Ok(())
    }

    #[setter]
    fn set_end2(&mut self, end: u64) -> PyResult<()> {
        *self.inner.end2_mut() = end;
        Ok(())
    }

    /// Set the name. `None` clears the name (sets it to an empty string).
    #[setter]
    fn set_name(&mut self, name: Option<String>) -> PyResult<()> {
        self.inner.set_name(name.as_deref().unwrap_or(""));
        Ok(())
    }

    /// Set the score. `None` clears the score (sets it to an empty string).
    #[setter]
    fn set_score(&mut self, score: Option<String>) -> PyResult<()> {
        self.inner.set_score(score.as_deref().unwrap_or(""));
        Ok(())
    }

    /// Set the strand of the first end. Accepts `"+"`, `"-"`, `"."`, `"?"`, or `None`.
    #[setter]
    fn set_strand1(&mut self, strand: Option<String>) -> PyResult<()> {
        match strand.as_deref() {
            None => self.inner.set_aux(8, ""),
            Some("+") => self.inner.set_aux(8, "+"),
            Some("-") => self.inner.set_aux(8, "-"),
            Some(".") => self.inner.set_aux(8, "."),
            Some("?") => self.inner.set_aux(8, "?"),
            Some(other) => {
                return err(format!("strand1 must be '+', '-', '.', or '?', got {:?}", other));
            }
        }
        Ok(())
    }

    /// Set the strand of the second end. Accepts `"+"`, `"-"`, `"."`, `"?"`, or `None`.
    #[setter]
    fn set_strand2(&mut self, strand: Option<String>) -> PyResult<()> {
        match strand.as_deref() {
            None => self.inner.set_aux(9, ""),
            Some("+") => self.inner.set_aux(9, "+"),
            Some("-") => self.inner.set_aux(9, "-"),
            Some(".") => self.inner.set_aux(9, "."),
            Some("?") => self.inner.set_aux(9, "?"),
            Some(other) => {
                return err(format!("strand2 must be '+', '-', '.', or '?', got {:?}", other));
            }
        }
        Ok(())
    }

    /// Replace the raw auxiliary field list.
    #[setter]
    fn set_aux(&mut self, fields: Vec<String>) -> PyResult<()> {
        let chrom1 = self.inner.chrom1().to_owned();
        let chrom2 = self.inner.chrom2().to_owned();
        let start1 = self.inner.start1();
        let end1 = self.inner.end1();
        let start2 = self.inner.start2();
        let end2 = self.inner.end2();
        let mut inner = bio::io::bedpe::Record::new();
        inner.set_chrom1(&chrom1);
        *inner.start1_mut() = start1;
        *inner.end1_mut() = end1;
        inner.set_chrom2(&chrom2);
        *inner.start2_mut() = start2;
        *inner.end2_mut() = end2;
        for field in fields {
            inner.push_aux(&field);
        }
        self.inner = inner;
        Ok(())
    }

    /// Append an auxiliary field.
    fn push_aux(&mut self, field: String) -> PyResult<()> {
        self.inner.push_aux(&field);
        Ok(())
    }

    fn __eq__(&self, other: &BedpeRecord) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.chrom1().hash(&mut h);
        self.inner.start1().hash(&mut h);
        self.inner.end1().hash(&mut h);
        self.inner.chrom2().hash(&mut h);
        self.inner.start2().hash(&mut h);
        self.inner.end2().hash(&mut h);
        let aux = read_aux(&self.inner);
        aux.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        let opt = |o: Option<&str>| match o {
            Some(v) => format!("{:?}", v),
            None => "None".to_string(),
        };
        format!(
            "BedpeRecord(chrom1={:?}, start1={}, end1={}, chrom2={:?}, start2={}, end2={}, name={}, score={}, strand1={}, strand2={})",
            self.inner.chrom1(),
            self.inner.start1(),
            self.inner.end1(),
            self.inner.chrom2(),
            self.inner.start2(),
            self.inner.end2(),
            opt(self.inner.name()),
            opt(self.inner.score()),
            opt(raw_strand(self.inner.aux(8)).as_deref()),
            opt(raw_strand(self.inner.aux(9)).as_deref())
        )
    }
}

/// A BEDPE reader. Reads from a path or from in-memory bytes.
#[pyclass(name = "BedpeReader", module = "roquefort")]
pub struct BedpeReader {
    source: Source,
}

#[pymethods]
impl BedpeReader {
    /// Create a new BEDPE reader. `source` is either a path (`str`) or a
    /// buffer-protocol object with the BEDPE content.
    #[new]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = parse_source(py, source)?;
        Ok(BedpeReader { source })
    }

    /// Read all records. Returns a list of `BedpeRecord`.
    fn records(&self) -> PyResult<Vec<BedpeRecord>> {
        let reader = source_reader(&self.source)?;
        let mut reader = bio::io::bedpe::Reader::new(reader);
        let mut out = Vec::new();
        for record in reader.records() {
            let record = record.map_err(py_err)?;
            out.push(BedpeRecord { inner: record });
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        "BedpeReader()".to_string()
    }
}

/// A BEDPE writer. Wraps the rust-bio `Writer`.
#[pyclass(name = "BedpeWriter", module = "roquefort")]
pub struct BedpeWriter {
    inner: Option<bio::io::bedpe::Writer<std::fs::File>>,
    closed: bool,
}

#[pymethods]
impl BedpeWriter {
    /// Create a new BEDPE writer, creating (or truncating) the file at `path`.
    #[new]
    fn new(path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = parse_path(path)?;
        let inner = bio::io::bedpe::Writer::to_file(&path).map_err(py_err)?;
        Ok(BedpeWriter {
            inner: Some(inner),
            closed: false,
        })
    }

    /// Write a `BedpeRecord`.
    fn write(&mut self, record: &BedpeRecord) -> PyResult<()> {
        self.ensure_open()?;
        let inner = self.inner.as_mut().expect("writer already closed");
        inner.write(&record.to_rust()).map_err(py_err)
    }

    /// Close the writer, flushing any pending data.
    fn close(&mut self) -> PyResult<()> {
        if !self.closed {
            if let Some(inner) = self.inner.take() {
                drop(inner);
            }
            self.closed = true;
        }
        Ok(())
    }

    fn __enter__(slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_value: &Bound<'_, PyAny>,
        _traceback: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        self.close()?;
        Ok(false)
    }

    fn __repr__(&self) -> String {
        format!("BedpeWriter(closed={})", self.closed)
    }
}

impl BedpeWriter {
    fn ensure_open(&self) -> PyResult<()> {
        if self.closed {
            return err("writer is closed");
        }
        Ok(())
    }
}
