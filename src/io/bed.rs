// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio BED IO module.

use pyo3::prelude::*;

use super::{parse_path, parse_source, py_err, source_reader, Source};
use crate::errors::err;

/// A BED record.
#[pyclass(name = "BedRecord", module = "roquefort")]
#[derive(Clone, Debug)]
pub struct BedRecord {
    inner: bio::io::bed::Record,
}

impl BedRecord {
    pub(crate) fn to_rust(&self) -> bio::io::bed::Record {
        self.inner.clone()
    }
}

fn raw_strand(s: Option<&str>) -> Option<String> {
    s.filter(|s| !s.is_empty()).map(|s| s.to_owned())
}

#[pymethods]
impl BedRecord {
    /// Create a new BED record. `aux` is the raw auxiliary field list
    /// (name, score, strand, ...); if given it is used as-is and
    /// `name`/`score`/`strand` must be `None`.
    #[new]
    #[pyo3(signature = (chrom = String::new(), start = 0, end = 0, name = None, score = None, strand = None, aux = None))]
    fn new(
        chrom: String,
        start: u64,
        end: u64,
        name: Option<String>,
        score: Option<String>,
        strand: Option<String>,
        aux: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if aux.is_some() && (name.is_some() || score.is_some() || strand.is_some()) {
            return err("aux cannot be combined with name/score/strand");
        }
        let mut inner = bio::io::bed::Record::new();
        inner.set_chrom(&chrom);
        inner.set_start(start);
        inner.set_end(end);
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
                if let Some(strand) = strand {
                    match strand.as_str() {
                        "+" => inner.set_aux(5, "+"),
                        "-" => inner.set_aux(5, "-"),
                        "." => inner.set_aux(5, "."),
                        "?" => inner.set_aux(5, "?"),
                        other => {
                            return err(format!("strand must be '+', '-', '.', or '?', got {:?}", other))
                        }
                    }
                }
            }
        }
        Ok(BedRecord { inner })
    }

    /// The chromosome of the feature.
    #[getter]
    fn chrom(&self) -> String {
        self.inner.chrom().to_owned()
    }

    /// The start position of the feature (0-based).
    #[getter]
    fn start(&self) -> u64 {
        self.inner.start()
    }

    /// The end position of the feature (0-based, not included).
    #[getter]
    fn end(&self) -> u64 {
        self.inner.end()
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

    /// The strand of the feature: `"+"`, `"-"`, `"."`, `"?"`, or `None` if not present.
    #[getter]
    fn strand(&self) -> Option<String> {
        raw_strand(self.inner.aux(5))
    }

    /// The raw auxiliary field list (name, score, strand, ...).
    #[getter]
    fn aux(&self) -> Vec<String> {
        let mut out = Vec::new();
        for i in 3.. {
            match self.inner.aux(i) {
                Some(s) => out.push(s.to_owned()),
                None => break,
            }
        }
        out
    }

    #[setter]
    fn set_chrom(&mut self, chrom: String) -> PyResult<()> {
        self.inner.set_chrom(&chrom);
        Ok(())
    }

    #[setter]
    fn set_start(&mut self, start: u64) -> PyResult<()> {
        *self.inner.start_mut() = start;
        Ok(())
    }

    #[setter]
    fn set_end(&mut self, end: u64) -> PyResult<()> {
        *self.inner.end_mut() = end;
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

    /// Set the strand. Accepts `"+"`, `"-"`, `"."`, `"?"`, or `None` (clears it).
    #[setter]
    fn set_strand(&mut self, strand: Option<String>) -> PyResult<()> {
        match strand.as_deref() {
            None => self.inner.set_aux(5, ""),
            Some("+") => self.inner.set_aux(5, "+"),
            Some("-") => self.inner.set_aux(5, "-"),
            Some(".") => self.inner.set_aux(5, "."),
            Some("?") => self.inner.set_aux(5, "?"),
            Some(other) => {
                return err(format!("strand must be '+', '-', '.', or '?', got {:?}", other));
            }
        }
        Ok(())
    }

    /// Replace the raw auxiliary field list.
    #[setter]
    fn set_aux(&mut self, fields: Vec<String>) -> PyResult<()> {
        let chrom = self.inner.chrom().to_owned();
        let start = self.inner.start();
        let end = self.inner.end();
        let mut inner = bio::io::bed::Record::new();
        inner.set_chrom(&chrom);
        *inner.start_mut() = start;
        *inner.end_mut() = end;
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

    fn __eq__(&self, other: &BedRecord) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.chrom().hash(&mut h);
        self.inner.start().hash(&mut h);
        self.inner.end().hash(&mut h);
        let mut aux: Vec<String> = Vec::new();
        for i in 3.. {
            match self.inner.aux(i) {
                Some(s) => aux.push(s.to_owned()),
                None => break,
            }
        }
        aux.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        let opt = |o: Option<&str>| match o {
            Some(v) => format!("{:?}", v),
            None => "None".to_string(),
        };
        format!(
            "BedRecord(chrom={:?}, start={}, end={}, name={}, score={}, strand={})",
            self.inner.chrom(),
            self.inner.start(),
            self.inner.end(),
            opt(self.inner.name()),
            opt(self.inner.score()),
            opt(raw_strand(self.inner.aux(5)).as_deref())
        )
    }
}

/// A BED reader. Reads from a path or from in-memory bytes.
#[pyclass(name = "BedReader", module = "roquefort")]
pub struct BedReader {
    source: Source,
}

#[pymethods]
impl BedReader {
    /// Create a new BED reader. `source` is either a path (`str`) or a
    /// buffer-protocol object with the BED content.
    #[new]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = parse_source(py, source)?;
        Ok(BedReader { source })
    }

    /// Read all records. Returns a list of `BedRecord`.
    fn records(&self) -> PyResult<Vec<BedRecord>> {
        let reader = source_reader(&self.source)?;
        let mut reader = bio::io::bed::Reader::new(reader);
        let mut out = Vec::new();
        for record in reader.records() {
            let record = record.map_err(py_err)?;
            out.push(BedRecord { inner: record });
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        "BedReader()".to_string()
    }
}

/// A BED writer. Wraps the rust-bio `Writer`.
#[pyclass(name = "BedWriter", module = "roquefort")]
pub struct BedWriter {
    inner: Option<bio::io::bed::Writer<std::fs::File>>,
    closed: bool,
}

#[pymethods]
impl BedWriter {
    /// Create a new BED writer, creating (or truncating) the file at `path`.
    #[new]
    fn new(path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = parse_path(path)?;
        let inner = bio::io::bed::Writer::to_file(&path).map_err(py_err)?;
        Ok(BedWriter {
            inner: Some(inner),
            closed: false,
        })
    }

    /// Write a `BedRecord`.
    fn write(&mut self, record: &BedRecord) -> PyResult<()> {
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
        format!("BedWriter(closed={})", self.closed)
    }
}

impl BedWriter {
    fn ensure_open(&self) -> PyResult<()> {
        if self.closed {
            return err("writer is closed");
        }
        Ok(())
    }
}
