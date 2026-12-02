// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio GFF IO module.

use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{parse_path, parse_source, py_err, source_reader, Source};
use crate::errors::err;

fn parse_fileformat(s: &str) -> PyResult<bio::io::gff::GffType> {
    s.parse::<bio::io::gff::GffType>()
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))
}

/// A GFF/GTF record.
#[pyclass(name = "GffRecord", module = "roquefort")]
#[derive(Clone, Debug)]
pub struct GffRecord {
    inner: bio::io::gff::Record,
}

/// Normalize an attributes mapping (`{"key": "value"}` or
/// `{"key": ["value1", "value2"]}`) into `{"key": ["value", ...]}`.
fn normalize_attributes<'py>(obj: &Bound<'py, PyAny>) -> PyResult<HashMap<String, Vec<String>>> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyErr::new::<pyo3::exceptions::PyTypeError, _>("attributes must be a dict"))?;
    let mut out: HashMap<String, Vec<String>> = HashMap::new();
    for (key, value) in dict.iter() {
        let key: String = key.extract()?;
        if let Ok(single) = value.extract::<String>() {
            out.entry(key).or_default().push(single);
        } else if let Ok(list) = value.extract::<Vec<String>>() {
            out.insert(key, list);
        } else {
            return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                "attribute values must be strings or lists of strings",
            ));
        }
    }
    Ok(out)
}

impl GffRecord {
    pub(crate) fn to_rust(&self) -> bio::io::gff::Record {
        self.inner.clone()
    }
}

#[pymethods]
impl GffRecord {
    /// Create a new GFF record.
    #[new]
    #[pyo3(signature = (seqname = String::new(), source = String::new(), feature_type = String::new(), start = 0, end = 0, score = None, strand = None, phase = None, attributes = None))]
    fn new(
        seqname: String,
        source: String,
        feature_type: String,
        start: u64,
        end: u64,
        score: Option<u64>,
        strand: Option<String>,
        phase: Option<u8>,
        attributes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut inner = bio::io::gff::Record::new();
        *inner.seqname_mut() = seqname;
        *inner.source_mut() = source;
        *inner.feature_type_mut() = feature_type;
        *inner.start_mut() = start;
        *inner.end_mut() = end;
        *inner.score_mut() = score.map(|s| s.to_string()).unwrap_or_else(|| ".".to_owned());
        *inner.strand_mut() = match strand {
            None => ".".to_owned(),
            Some(s) => validate_strand(&s)?,
        };
        *inner.phase_mut() = bio::io::gff::Phase::try_from(phase).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string())
        })?;
        if let Some(attrs) = attributes {
            let attrs = normalize_attributes(attrs)?;
            let mm = inner.attributes_mut();
            for (k, v) in attrs {
                for value in v {
                    mm.insert(k.clone(), value);
                }
            }
        }
        Ok(GffRecord { inner })
    }

    /// The sequence name of the feature.
    #[getter]
    fn seqname(&self) -> String {
        self.inner.seqname().to_owned()
    }

    /// The source of the feature.
    #[getter]
    fn source(&self) -> String {
        self.inner.source().to_owned()
    }

    /// The type of the feature.
    #[getter]
    fn feature_type(&self) -> String {
        self.inner.feature_type().to_owned()
    }

    /// The start position of the feature (1-based).
    #[getter]
    fn start(&self) -> u64 {
        *self.inner.start()
    }

    /// The end position of the feature (1-based, not included).
    #[getter]
    fn end(&self) -> u64 {
        *self.inner.end()
    }

    /// The score of the feature, or `None` if missing (`"."`).
    #[getter]
    fn score(&self) -> Option<u64> {
        self.inner.score()
    }

    /// The strand of the feature: `"+"`, `"-"`, or the raw stored value
    /// (e.g. `"."` or `"?"`).
    #[getter]
    fn strand(&self) -> String {
        let mut clone = self.inner.clone();
        clone.strand_mut().clone()
    }

    /// The phase of the feature: `0`, `1`, `2`, or `None` if not applicable.
    #[getter]
    fn phase(&self) -> Option<u8> {
        let phase = self.inner.phase().clone();
        let value: Option<u8> = phase.try_into().unwrap();
        value
    }

    /// The attributes of the feature, as a dict mapping each key to a list of
    /// values.
    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        let mut by_key: HashMap<String, Vec<String>> = HashMap::new();
        for (key, value) in self.inner.attributes().flat_iter() {
            by_key.entry(key.clone()).or_default().push(value.clone());
        }
        for (key, values) in by_key {
            dict.set_item(key, values)?;
        }
        Ok(dict.into())
    }

    #[setter]
    fn set_seqname(&mut self, seqname: String) -> PyResult<()> {
        *self.inner.seqname_mut() = seqname;
        Ok(())
    }

    #[setter]
    fn set_source(&mut self, source: String) -> PyResult<()> {
        *self.inner.source_mut() = source;
        Ok(())
    }

    #[setter]
    fn set_feature_type(&mut self, feature_type: String) -> PyResult<()> {
        *self.inner.feature_type_mut() = feature_type;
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

    #[setter]
    fn set_score(&mut self, score: Option<u64>) -> PyResult<()> {
        *self.inner.score_mut() = score.map(|s| s.to_string()).unwrap_or_else(|| ".".to_owned());
        Ok(())
    }

    #[setter]
    fn set_strand(&mut self, strand: Option<String>) -> PyResult<()> {
        *self.inner.strand_mut() = match strand {
            None => ".".to_owned(),
            Some(s) => validate_strand(&s)?,
        };
        Ok(())
    }

    #[setter]
    fn set_phase(&mut self, phase: Option<u8>) -> PyResult<()> {
        *self.inner.phase_mut() = bio::io::gff::Phase::try_from(phase).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string())
        })?;
        Ok(())
    }

    #[setter]
    fn set_attributes(&mut self, attributes: &Bound<'_, PyAny>) -> PyResult<()> {
        let attrs = normalize_attributes(attributes)?;
        let mm = self.inner.attributes_mut();
        mm.clear();
        for (k, v) in attrs {
            for value in v {
                mm.insert(k.clone(), value);
            }
        }
        Ok(())
    }

    fn __eq__(&self, other: &GffRecord) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.inner.seqname().hash(&mut h);
        self.inner.source().hash(&mut h);
        self.inner.feature_type().hash(&mut h);
        self.inner.start().hash(&mut h);
        self.inner.end().hash(&mut h);
        self.inner.score().hash(&mut h);
        let phase: Option<u8> = self.inner.phase().clone().try_into().unwrap();
        phase.hash(&mut h);
        let mut attrs: Vec<(String, String)> = self
            .inner
            .attributes()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        attrs.sort();
        attrs.hash(&mut h);
        h.finish()
    }

    fn __repr__(&self) -> String {
        let score = match self.inner.score() {
            Some(s) => s.to_string(),
            None => "None".to_string(),
        };
        let strand = {
            let mut c = self.inner.clone();
            c.strand_mut().clone()
        };
        let phase = {
            let p = self.inner.phase().clone();
            let v: Option<u8> = p.try_into().unwrap();
            match v {
                Some(p) => p.to_string(),
                None => "None".to_string(),
            }
        };
        let mut by_key: HashMap<String, Vec<String>> = HashMap::new();
        for (k, v) in self.inner.attributes().flat_iter() {
            by_key.entry(k.clone()).or_default().push(v.clone());
        }
        format!(
            "GffRecord(seqname={:?}, source={:?}, feature_type={:?}, start={}, end={}, score={}, strand={:?}, phase={}, attributes={:?})",
            self.inner.seqname(),
            self.inner.source(),
            self.inner.feature_type(),
            self.inner.start(),
            self.inner.end(),
            score,
            strand,
            phase,
            by_key
        )
    }
}

fn validate_strand(s: &str) -> PyResult<String> {
    match s {
        "+" | "-" | "." | "?" => Ok(s.to_owned()),
        other => err(format!("strand must be '+', '-', '.', or '?', got {:?}", other)),
    }
}

/// A GFF/GTF reader. Reads from a path or from in-memory bytes.
#[pyclass(name = "GffReader", module = "roquefort")]
pub struct GffReader {
    source: Source,
    fileformat: bio::io::gff::GffType,
}

#[pymethods]
impl GffReader {
    /// Create a new GFF reader. `source` is either a path (`str`) or a
    /// buffer-protocol object with the GFF content. `fileformat` is one of
    /// `"gff3"`, `"gff2"`, `"gtf2"`.
    #[new]
    #[pyo3(signature = (source, fileformat = "gff3"))]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>, fileformat: &str) -> PyResult<Self> {
        let source = parse_source(py, source)?;
        let fileformat = parse_fileformat(fileformat)?;
        Ok(GffReader {
            source,
            fileformat,
        })
    }

    /// Read all records. Returns a list of `GffRecord`.
    fn records(&self) -> PyResult<Vec<GffRecord>> {
        let reader = source_reader(&self.source)?;
        let mut reader = bio::io::gff::Reader::new(reader, self.fileformat);
        let mut out = Vec::new();
        for record in reader.records() {
            let record = record.map_err(|e| py_err(e.to_string()))?;
            out.push(GffRecord { inner: record });
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        "GffReader()".to_string()
    }
}

/// A GFF/GTF writer. Wraps the rust-bio `Writer`.
/// Whether a byte must be percent-encoded in a GFF3 column-9 tag or value.
/// Mirrors rust-bio's `gff3_must_encode`.
fn gff3_must_encode(b: u8) -> bool {
    match b {
        b'\t' | b'\n' | b'\r' | b'%' | b';' | b'=' | b'&' | b',' => true,
        0x00..=0x1f | 0x7f => true,
        _ => false,
    }
}

/// Percent-encode a string for a GFF3 column-9 tag or value.
/// Mirrors rust-bio's `gff3_encode`.
fn gff3_encode(s: &str) -> String {
    let bytes = s.as_bytes();
    if !bytes.iter().any(|&b| gff3_must_encode(b)) {
        return s.to_owned();
    }
    let mut out = Vec::with_capacity(s.len());
    for &b in bytes {
        if gff3_must_encode(b) {
            out.push(b'%');
            out.push(hex_upper(b >> 4));
            out.push(hex_upper(b & 0x0f));
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).expect("gff3_encode produced invalid UTF-8")
}

fn hex_upper(n: u8) -> u8 {
    if n < 10 {
        b'0' + n
    } else {
        b'A' + (n - 10)
    }
}

/// Serialize the attributes of a record as a column-9 string.
///
/// rust-bio's `Writer` iterates `attributes.iter()`, which yields only the
/// first value per key — silently dropping additional values. This wrapper
/// serializes every value instead.
fn encode_attributes(
    attributes: &bio::io::gff::Record,
    fileformat: bio::io::gff::GffType,
) -> String {
    let (delim, term, vdelim) = match fileformat {
        bio::io::gff::GffType::GFF3 => (b'=', b';', b','),
        bio::io::gff::GffType::GFF2 => (b' ', b';', 0u8),
        bio::io::gff::GffType::GTF2 => (b' ', b';', 0u8),
        bio::io::gff::GffType::Any(x, y, z) => (x, y, z),
    };
    let delim = delim as char;
    let term = term as char;
    let vdelim = vdelim as char;
    let is_gff3 = fileformat == bio::io::gff::GffType::GFF3;
    let encode = if is_gff3 {
        gff3_encode
    } else {
        |s: &str| s.to_owned()
    };
    let mut pairs = Vec::new();
    // Group values by key, preserving first-seen key order.
    let mut keys: Vec<String> = Vec::new();
    let mut by_key: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    for (key, value) in attributes.attributes().flat_iter() {
        let key = key.clone();
        if !by_key.contains_key(&key) {
            keys.push(key.clone());
        }
        by_key.entry(key).or_default().push(value.clone());
    }
    for key in &keys {
        let values = &by_key[key];
        if is_gff3 {
            // GFF3: one pair per key, values comma-separated.
            let encoded_values: Vec<String> = values.iter().map(|v| encode(v)).collect();
            pairs.push(format!("{}{}{}", encode(key), delim, encoded_values.join(",")));
        } else if vdelim != '\0' {
            let encoded_values: Vec<String> = values.iter().map(|v| encode(v)).collect();
            pairs.push(format!("{}{}{}", encode(key), delim, encoded_values.join(vdelim.to_string().as_str())));
        } else {
            // GFF2/GTF2: one pair per value.
            for value in values {
                pairs.push(format!("{}{}{}", encode(key), delim, encode(value)));
            }
        }
    }
    pairs.join(&term.to_string())
}

#[pyclass(name = "GffWriter", module = "roquefort")]
pub struct GffWriter {
    inner: Option<csv::Writer<std::fs::File>>,
    fileformat: bio::io::gff::GffType,
    closed: bool,
}

#[pymethods]
impl GffWriter {
    /// Create a new GFF writer, creating (or truncating) the file at `path`.
    /// `fileformat` is one of `"gff3"`, `"gff2"`, `"gtf2"`.
    #[new]
    #[pyo3(signature = (path, fileformat = "gff3"))]
    fn new(path: &Bound<'_, PyAny>, fileformat: &str) -> PyResult<Self> {
        let fileformat = parse_fileformat(fileformat)?;
        let path = parse_path(path)?;
        let file = std::fs::File::create(&path).map_err(py_err)?;
        let inner = csv::WriterBuilder::new()
            .delimiter(b'\t')
            .flexible(true)
            .from_writer(file);
        Ok(GffWriter {
            inner: Some(inner),
            fileformat,
            closed: false,
        })
    }

    /// Write a `GffRecord`.
    fn write(&mut self, record: &GffRecord) -> PyResult<()> {
        self.ensure_open()?;
        let inner = self.inner.as_mut().expect("writer already closed");
        let mut clone = record.inner.clone();
        let attributes = encode_attributes(&clone, self.fileformat);
        let phase: Option<u8> = clone.phase().clone().try_into().unwrap();
        let phase = match phase {
            Some(p) => p.to_string(),
            None => ".".to_owned(),
        };
        let score = clone.score_mut().clone();
        let strand = clone.strand_mut().clone();
        inner
            .serialize((
                clone.seqname(),
                clone.source(),
                clone.feature_type(),
                clone.start(),
                clone.end(),
                score.as_str(),
                strand.as_str(),
                phase.as_str(),
                attributes.as_str(),
            ))
            .map_err(py_err)
    }

    /// Close the writer, flushing any pending data.
    fn close(&mut self) -> PyResult<()> {
        if !self.closed {
            if let Some(mut inner) = self.inner.take() {
                inner.flush().map_err(py_err)?;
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
        format!("GffWriter(closed={})", self.closed)
    }
}

impl GffWriter {
    fn ensure_open(&self) -> PyResult<()> {
        if self.closed {
            return err("writer is closed");
        }
        Ok(())
    }
}
