// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio FASTX IO module.

use pyo3::prelude::*;

use super::{parse_source, py_err, source_reader, Source};
use crate::errors::err;
use crate::seq::{Echo, Seq};
use bio::io::fastx::Record as _;

use crate::io::fasta::FastaRecord;
use crate::io::fastq::FastqRecord;

/// A record from a FASTA/FASTQ file, as detected by the reader.
#[pyclass(name = "FastxRecord", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastxRecord {
    kind: String, // "fasta" or "fastq"
    id: String,
    desc: Option<String>,
    seq: Seq,
    qual: Option<Seq>,
}

impl From<bio::io::fastx::EitherRecord> for FastxRecord {
    fn from(record: bio::io::fastx::EitherRecord) -> Self {
        match record {
            bio::io::fastx::EitherRecord::FASTA(f) => FastxRecord {
                kind: "fasta".to_owned(),
                id: f.id().to_owned(),
                desc: f.desc().map(|d| d.to_owned()),
                seq: Seq {
                    bytes: f.seq().to_vec(),
                    echo: Echo::Bytes,
                },
                qual: None,
            },
            bio::io::fastx::EitherRecord::FASTQ(f) => FastxRecord {
                kind: "fastq".to_owned(),
                id: f.id().to_owned(),
                desc: f.desc().map(|d| d.to_owned()),
                seq: Seq {
                    bytes: f.seq().to_vec(),
                    echo: Echo::Bytes,
                },
                qual: Some(Seq {
                    bytes: f.qual().to_vec(),
                    echo: Echo::Bytes,
                }),
            },
        }
    }
}

impl FastxRecord {
    pub(crate) fn to_rust(&self) -> bio::io::fastx::EitherRecord {
        if self.kind == "fastq" {
            bio::io::fastx::EitherRecord::FASTQ(bio::io::fastq::Record::with_attrs(
                &self.id,
                self.desc.as_deref(),
                &self.seq.bytes,
                self.qual.as_ref().map(|q| q.bytes.as_slice()).unwrap_or(b""),
            ))
        } else {
            bio::io::fastx::EitherRecord::FASTA(bio::io::fasta::Record::with_attrs(
                &self.id,
                self.desc.as_deref(),
                &self.seq.bytes,
            ))
        }
    }
}

#[pymethods]
impl FastxRecord {
    /// Create a new FASTA/FASTQ record. `kind` is `"fasta"` or `"fastq"`
    /// (default: `"fastq"` if `qual` is given, otherwise `"fasta"`).
    /// `seq` and `qual` are buffer-protocol objects or `str`.
    #[new]
    #[pyo3(signature = (id, desc = None, seq = None, qual = None, kind = None))]
    fn new(
        id: String,
        desc: Option<String>,
        seq: Option<Seq>,
        qual: Option<Seq>,
        kind: Option<String>,
    ) -> PyResult<Self> {
        let seq = seq.unwrap_or(Seq {
            bytes: Vec::new(),
            echo: Echo::Bytes,
        });
        let qual = qual;
        let kind = match kind {
            Some(k) => k,
            None => {
                if qual.is_some() {
                    "fastq".to_owned()
                } else {
                    "fasta".to_owned()
                }
            }
        };
        if kind != "fasta" && kind != "fastq" {
            return err(format!("kind must be 'fasta' or 'fastq', got {:?}", kind));
        }
        if kind == "fasta" && qual.is_some() {
            return err("qual is not allowed for a fasta record");
        }
        Ok(FastxRecord {
            kind,
            id,
            desc,
            seq,
            qual,
        })
    }

    /// The record kind: `"fasta"` or `"fastq"`.
    #[getter]
    fn kind(&self) -> String {
        self.kind.clone()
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

    /// The base qualities (one ASCII byte per sequence base), or `None` for a
    /// FASTA record.
    #[getter]
    fn qual<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match &self.qual {
            Some(q) => Ok(Some(q.to_py(py)?)),
            None => Ok(None),
        }
    }

    /// Set the record quality scores. `qual` is a buffer-protocol object or
    /// `str`, or `None` to clear the scores. Setting qualities switches the
    /// record to `"fastq"` kind; clearing them switches it back to `"fasta"`.
    #[setter]
    fn set_qual(&mut self, qual: Option<Seq>) {
        self.qual = qual;
        self.kind = if self.qual.is_some() {
            "fastq".to_owned()
        } else {
            "fasta".to_owned()
        };
    }

    /// Check the validity of the record. Raises `ValueError` if the id is
    /// empty, the sequence is not ASCII, or (for FASTQ) the qualities are
    /// invalid or have the wrong length.
    fn check(&self) -> PyResult<()> {
        self.to_rust().check().map_err(py_err)
    }

    /// Whether the record is empty (no id, no description, no sequence).
    fn is_empty(&self) -> bool {
        self.id.is_empty()
            && self.desc.is_none()
            && self.seq.bytes.is_empty()
            && self.qual.as_ref().map(|q| q.bytes.is_empty()).unwrap_or(true)
    }

    /// Convert this record to a `FastaRecord` (drops qualities).
    fn to_fasta(&self) -> FastaRecord {
        FastaRecord {
            id: self.id.clone(),
            desc: self.desc.clone(),
            seq: self.seq.clone(),
        }
    }

    /// Convert this record to a `FastqRecord`. `default_qual` is used to fill
    /// in qualities for a FASTA record (default: `33`, `'!'`).
    #[pyo3(signature = (default_qual = 33))]
    fn to_fastq(&self, default_qual: u8) -> FastqRecord {
        let qual = self.qual.clone().unwrap_or(Seq {
            bytes: vec![default_qual; self.seq.bytes.len()],
            echo: Echo::Bytes,
        });
        FastqRecord {
            id: self.id.clone(),
            desc: self.desc.clone(),
            seq: self.seq.clone(),
            qual,
        }
    }

    fn __eq__(&self, other: &FastxRecord) -> bool {
        self.kind == other.kind
            && self.id == other.id
            && self.desc == other.desc
            && self.seq.bytes == other.seq.bytes
            && self.qual.as_ref().map(|q| &q.bytes) == other.qual.as_ref().map(|q| &q.bytes)
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.kind.hash(&mut h);
        self.id.hash(&mut h);
        self.desc.hash(&mut h);
        self.seq.bytes.hash(&mut h);
        self.qual.as_ref().map(|q| &q.bytes).hash(&mut h);
        h.finish()
    }

    fn __str__(&self) -> String {
        if self.kind == "fastq" {
            let header = match &self.desc {
                Some(desc) => format!("{} {}", self.id, desc),
                None => self.id.clone(),
            };
            let qual = self.qual.as_ref().map(|q| q.bytes.as_slice()).unwrap_or(b"");
            format!(
                "@{}\n{}\n+\n{}\n",
                header,
                String::from_utf8_lossy(&self.seq.bytes),
                String::from_utf8_lossy(qual)
            )
        } else {
            let header = match &self.desc {
                Some(desc) => format!("{} {}", self.id, desc),
                None => self.id.clone(),
            };
            format!(
                ">{}\n{}\n",
                header,
                String::from_utf8_lossy(&self.seq.bytes)
            )
        }
    }

    fn __repr__(&self) -> String {
        let desc = match &self.desc {
            Some(d) => format!("{:?}", d),
            None => "None".to_string(),
        };
        let qual = match &self.qual {
            Some(q) => format!("{:?}", String::from_utf8_lossy(&q.bytes)),
            None => "None".to_string(),
        };
        format!(
            "FastxRecord(kind={:?}, id={:?}, desc={}, seq={:?}, qual={})",
            self.kind,
            self.id,
            desc,
            String::from_utf8_lossy(&self.seq.bytes),
            qual
        )
    }
}

/// A FASTA/FASTQ reader that detects the format from the content.
#[pyclass(name = "FastxReader", module = "roquefort")]
pub struct FastxReader {
    source: Source,
}

impl FastxReader {
    fn build_reader(
        &self,
    ) -> PyResult<bio::io::fastx::EitherRecords<Box<dyn std::io::BufRead>>> {
        let reader = source_reader(&self.source)?;
        Ok(bio::io::fastx::EitherRecords::new(reader))
    }
}

#[pymethods]
impl FastxReader {
    /// Create a new FASTA/FASTQ reader. `source` is either a path (`str`) or a
    /// buffer-protocol object with the FASTA/FASTQ content.
    #[new]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = parse_source(py, source)?;
        Ok(FastxReader { source })
    }

    /// Detect the file kind: `"fasta"` or `"fastq"`. Raises `ValueError` on
    /// empty or invalid content.
    fn kind(&self) -> PyResult<String> {
        let mut reader = self.build_reader()?;
        let kind = reader.kind().map_err(py_err)?;
        Ok(match kind {
            bio::io::fastx::Kind::FASTA => "fasta".to_owned(),
            bio::io::fastx::Kind::FASTQ => "fastq".to_owned(),
        })
    }

    /// Read all records. Returns a list of `FastxRecord`.
    fn records(&self) -> PyResult<Vec<FastxRecord>> {
        let reader = self.build_reader()?;
        let mut out = Vec::new();
        for record in reader {
            let record = record.map_err(py_err)?;
            out.push(FastxRecord::from(record));
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        "FastxReader()".to_string()
    }
}
