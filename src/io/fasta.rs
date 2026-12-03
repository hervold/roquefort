// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio FASTA IO module.

use pyo3::prelude::*;

use super::{parse_path, parse_source, py_err, source_reader, Source};
use crate::errors::err;
use crate::seq::{Echo, Seq};

/// A FASTA record.
#[pyclass(name = "FastaRecord", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastaRecord {
    pub(crate) id: String,
    pub(crate) desc: Option<String>,
    pub(crate) seq: Seq,
}

impl From<bio::io::fasta::Record> for FastaRecord {
    fn from(record: bio::io::fasta::Record) -> Self {
        FastaRecord {
            id: record.id().to_owned(),
            desc: record.desc().map(|d| d.to_owned()),
            seq: Seq {
                bytes: record.seq().to_vec(),
                echo: Echo::Bytes,
            },
        }
    }
}

impl FastaRecord {
    pub(crate) fn to_rust(&self) -> bio::io::fasta::Record {
        bio::io::fasta::Record::with_attrs(&self.id, self.desc.as_deref(), &self.seq.bytes)
    }
}

#[pymethods]
impl FastaRecord {
    /// Create a new FASTA record. `seq` is a buffer-protocol object or `str`.
    #[new]
    #[pyo3(signature = (id, desc = None, seq = None))]
    fn new(
        id: String,
        desc: Option<String>,
        seq: Option<Seq>,
    ) -> PyResult<Self> {
        let seq = seq.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        Ok(FastaRecord { id, desc, seq })
    }

    /// The record id (the part of the header before the first whitespace).
    #[getter]
    fn id(&self) -> String {
        self.id.clone()
    }

    /// Set the record id.
    #[setter]
    fn set_id(&mut self, id: String) {
        self.id = id;
    }

    /// The record description (the rest of the header line), if any.
    #[getter]
    fn desc(&self) -> Option<String> {
        self.desc.clone()
    }

    /// Set the record description. `None` clears the description.
    #[setter]
    fn set_desc(&mut self, desc: Option<String>) {
        self.desc = desc;
    }

    /// The record sequence.
    #[getter]
    fn seq<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.seq.to_py(py)
    }

    /// Set the record sequence. `seq` is a buffer-protocol object or `str`.
    #[setter]
    fn set_seq(&mut self, seq: Seq) {
        self.seq = seq;
    }

    /// Check the validity of the record. Raises `ValueError` if the id is
    /// empty, the sequence is not ASCII, or contains invalid characters.
    fn check(&self) -> PyResult<()> {
        self.to_rust().check().map_err(py_err)
    }

    /// Whether the record is empty (no id, no description, no sequence).
    fn is_empty(&self) -> bool {
        self.id.is_empty() && self.desc.is_none() && self.seq.bytes.is_empty()
    }

    fn __eq__(&self, other: &FastaRecord) -> bool {
        self.id == other.id && self.desc == other.desc && self.seq.bytes == other.seq.bytes
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.id.hash(&mut h);
        self.desc.hash(&mut h);
        self.seq.bytes.hash(&mut h);
        h.finish()
    }

    fn __str__(&self) -> String {
        match &self.desc {
            Some(desc) => format!(">{} {}\n{}\n", self.id, desc, String::from_utf8_lossy(&self.seq.bytes)),
            None => format!(">{}\n{}\n", self.id, String::from_utf8_lossy(&self.seq.bytes)),
        }
    }

    fn __repr__(&self) -> String {
        let desc = match &self.desc {
            Some(d) => format!("{:?}", d),
            None => "None".to_string(),
        };
        format!(
            "FastaRecord(id={:?}, desc={}, seq={:?})",
            self.id,
            desc,
            String::from_utf8_lossy(&self.seq.bytes)
        )
    }
}

/// A FASTA reader. Reads from a path or from in-memory bytes.
#[pyclass(name = "FastaReader", module = "roquefort")]
pub struct FastaReader {
    source: Source,
}

impl FastaReader {
    fn build_reader(&self) -> PyResult<bio::io::fasta::Reader<Box<dyn std::io::BufRead>>> {
        let reader = source_reader(&self.source)?;
        Ok(bio::io::fasta::Reader::from_bufread(reader))
    }
}

#[pymethods]
impl FastaReader {
    /// Create a new FASTA reader. `source` is either a path (`str`) or a
    /// buffer-protocol object with the FASTA content.
    #[new]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = parse_source(py, source)?;
        Ok(FastaReader { source })
    }

    /// Read all records. Returns a list of `FastaRecord`.
    fn records(&self) -> PyResult<Vec<FastaRecord>> {
        let reader = self.build_reader()?;
        let mut out = Vec::new();
        for record in reader.records() {
            let record = record.map_err(py_err)?;
            out.push(FastaRecord::from(record));
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        "FastaReader()".to_string()
    }
}

/// A FASTA writer. Wraps the rust-bio `Writer`.
#[pyclass(name = "FastaWriter", module = "roquefort")]
pub struct FastaWriter {
    inner: bio::io::fasta::Writer<std::fs::File>,
    closed: bool,
}

#[pymethods]
impl FastaWriter {
    /// Create a new FASTA writer, creating (or truncating) the file at `path`.
    #[new]
    fn new(path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = parse_path(path)?;
        let inner = bio::io::fasta::Writer::to_file(&path).map_err(py_err)?;
        Ok(FastaWriter {
            inner,
            closed: false,
        })
    }

    /// Set the line-wrap width in characters, or `None` to write the sequence
    /// on a single line.
    fn set_linewrap(&mut self, linewrap: Option<usize>) -> PyResult<()> {
        self.ensure_open()?;
        self.inner.set_linewrap(linewrap);
        Ok(())
    }

    /// Write a FASTA record. `seq` is a buffer-protocol object or `str`.
    #[pyo3(signature = (id, desc = None, seq = None))]
    fn write(
        &mut self,
        id: &str,
        desc: Option<&str>,
        seq: Option<Seq>,
    ) -> PyResult<()> {
        self.ensure_open()?;
        let seq = seq.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        self.inner.write(id, desc, &seq.bytes).map_err(py_err)
    }

    /// Write a `FastaRecord`.
    fn write_record(&mut self, record: &FastaRecord) -> PyResult<()> {
        self.ensure_open()?;
        self.inner
            .write_record(&record.to_rust())
            .map_err(py_err)
    }

    /// Flush the writer, ensuring everything is written.
    fn flush(&mut self) -> PyResult<()> {
        self.ensure_open()?;
        self.inner.flush().map_err(py_err)
    }

    /// Close the writer, flushing any pending data.
    fn close(&mut self) -> PyResult<()> {
        if !self.closed {
            self.inner.flush().map_err(py_err)?;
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
        format!("FastaWriter(closed={})", self.closed)
    }
}

impl FastaWriter {
    fn ensure_open(&self) -> PyResult<()> {
        if self.closed {
            return err("writer is closed");
        }
        Ok(())
    }
}
