// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio FASTQ IO module.

use pyo3::prelude::*;

use super::{parse_path, parse_source, py_err, source_reader, Source};
use crate::errors::err;
use crate::seq::{Echo, Seq};

/// A FASTQ record.
#[pyclass(name = "FastqRecord", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastqRecord {
    pub(crate) id: String,
    pub(crate) desc: Option<String>,
    pub(crate) seq: Seq,
    pub(crate) qual: Seq,
}

impl From<bio::io::fastq::Record> for FastqRecord {
    fn from(record: bio::io::fastq::Record) -> Self {
        FastqRecord {
            id: record.id().to_owned(),
            desc: record.desc().map(|d| d.to_owned()),
            seq: Seq {
                bytes: record.seq().to_vec(),
                echo: Echo::Bytes,
            },
            qual: Seq {
                bytes: record.qual().to_vec(),
                echo: Echo::Bytes,
            },
        }
    }
}

impl FastqRecord {
    pub(crate) fn to_rust(&self) -> bio::io::fastq::Record {
        bio::io::fastq::Record::with_attrs(
            &self.id,
            self.desc.as_deref(),
            &self.seq.bytes,
            &self.qual.bytes,
        )
    }
}

#[pymethods]
impl FastqRecord {
    /// Create a new FASTQ record. `seq` and `qual` are buffer-protocol objects or `str`.
    #[new]
    #[pyo3(signature = (id, desc = None, seq = None, qual = None))]
    fn new(
        id: String,
        desc: Option<String>,
        seq: Option<Seq>,
        qual: Option<Seq>,
    ) -> PyResult<Self> {
        let seq = seq.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        let qual = qual.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        Ok(FastqRecord {
            id,
            desc,
            seq,
            qual,
        })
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

    /// The base qualities (one ASCII byte per sequence base).
    #[getter]
    fn qual<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.qual.to_py(py)
    }

    /// Check the validity of the record. Raises `ValueError` if the id is
    /// empty, the sequence or qualities are not ASCII, the sequence contains
    /// invalid characters, or sequence and qualities have different lengths.
    fn check(&self) -> PyResult<()> {
        self.to_rust().check().map_err(py_err)
    }

    /// Whether the record is empty (no id, no description, no sequence, no
    /// qualities).
    fn is_empty(&self) -> bool {
        self.id.is_empty()
            && self.desc.is_none()
            && self.seq.bytes.is_empty()
            && self.qual.bytes.is_empty()
    }

    fn __eq__(&self, other: &FastqRecord) -> bool {
        self.id == other.id
            && self.desc == other.desc
            && self.seq.bytes == other.seq.bytes
            && self.qual.bytes == other.qual.bytes
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.id.hash(&mut h);
        self.desc.hash(&mut h);
        self.seq.bytes.hash(&mut h);
        self.qual.bytes.hash(&mut h);
        h.finish()
    }

    fn __str__(&self) -> String {
        let header = match &self.desc {
            Some(desc) => format!("{} {}", self.id, desc),
            None => self.id.clone(),
        };
        format!(
            "@{}\n{}\n+\n{}\n",
            header,
            String::from_utf8_lossy(&self.seq.bytes),
            String::from_utf8_lossy(&self.qual.bytes)
        )
    }

    fn __repr__(&self) -> String {
        let desc = match &self.desc {
            Some(d) => format!("{:?}", d),
            None => "None".to_string(),
        };
        format!(
            "FastqRecord(id={:?}, desc={}, seq={:?}, qual={:?})",
            self.id,
            desc,
            String::from_utf8_lossy(&self.seq.bytes),
            String::from_utf8_lossy(&self.qual.bytes)
        )
    }
}

/// A FASTQ reader. Reads from a path or from in-memory bytes.
#[pyclass(name = "FastqReader", module = "roquefort")]
pub struct FastqReader {
    source: Source,
}

impl FastqReader {
    fn build_reader(&self) -> PyResult<bio::io::fastq::Reader<Box<dyn std::io::BufRead>>> {
        let reader = source_reader(&self.source)?;
        Ok(bio::io::fastq::Reader::from_bufread(reader))
    }
}

#[pymethods]
impl FastqReader {
    /// Create a new FASTQ reader. `source` is either a path (`str`) or a
    /// buffer-protocol object with the FASTQ content.
    #[new]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = parse_source(py, source)?;
        Ok(FastqReader { source })
    }

    /// Read all records. Returns a list of `FastqRecord`.
    fn records(&self) -> PyResult<Vec<FastqRecord>> {
        let reader = self.build_reader()?;
        let mut out = Vec::new();
        for record in reader.records() {
            let record = record.map_err(py_err)?;
            out.push(FastqRecord::from(record));
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        "FastqReader()".to_string()
    }
}

/// A FASTQ writer. Wraps the rust-bio `Writer`.
#[pyclass(name = "FastqWriter", module = "roquefort")]
pub struct FastqWriter {
    inner: bio::io::fastq::Writer<std::fs::File>,
    closed: bool,
}

#[pymethods]
impl FastqWriter {
    /// Create a new FASTQ writer, creating (or truncating) the file at `path`.
    #[new]
    fn new(path: &Bound<'_, PyAny>) -> PyResult<Self> {
        let path = parse_path(path)?;
        let inner = bio::io::fastq::Writer::to_file(&path).map_err(py_err)?;
        Ok(FastqWriter {
            inner,
            closed: false,
        })
    }

    /// Write a FASTQ record. `seq` and `qual` are buffer-protocol objects or `str`.
    #[pyo3(signature = (id, desc = None, seq = None, qual = None))]
    fn write(
        &mut self,
        id: &str,
        desc: Option<&str>,
        seq: Option<Seq>,
        qual: Option<Seq>,
    ) -> PyResult<()> {
        self.ensure_open()?;
        let seq = seq.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        let qual = qual.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        self.inner.write(id, desc, &seq.bytes, &qual.bytes).map_err(py_err)
    }

    /// Write a `FastqRecord`.
    fn write_record(&mut self, record: &FastqRecord) -> PyResult<()> {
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
        format!("FastqWriter(closed={})", self.closed)
    }
}

impl FastqWriter {
    fn ensure_open(&self) -> PyResult<()> {
        if self.closed {
            return err("writer is closed");
        }
        Ok(())
    }
}
