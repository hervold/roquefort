// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrappers for the rust-bio IO modules.

pub mod bed;
pub mod bedpe;
pub mod fastx;
pub mod fasta;
pub mod fastq;
pub mod gff;
pub mod newick;

use std::io;
use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;


/// A source of records: either a path on disk or in-memory bytes.
pub(crate) enum Source {
    Path(PathBuf),
    Bytes(Vec<u8>),
}

/// Parse a reader source argument: a string is treated as a path, any
/// buffer-protocol object (`bytes`, `bytearray`, `memoryview`, NumPy arrays,
/// ...) is treated as in-memory content.
pub(crate) fn parse_source<'py>(
    py: Python<'py>,
    source: &Bound<'py, PyAny>,
) -> PyResult<Source> {
    if let Ok(path) = source.extract::<String>() {
        return Ok(Source::Path(PathBuf::from(path)));
    }
    // Accept pathlib.Path (or any os.PathLike) as a path source.
    if let Ok(path) = source.extract::<std::path::PathBuf>() {
        return Ok(Source::Path(path));
    }
    let buf = PyBuffer::get(source).map_err(|_| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "source must be a path (str) or a buffer (bytes, bytearray, memoryview, ...)",
        )
    })?;
    let slice = buf.as_slice(py).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>("source buffer must be C-contiguous")
    })?;
    let mut bytes = Vec::with_capacity(slice.len());
    for cell in slice {
        bytes.push(cell.get());
    }
    Ok(Source::Bytes(bytes))
}

/// Extract a `PathBuf` from a path-like argument (`str`, `os.PathLike`, ...).
pub(crate) fn parse_path<'py>(source: &Bound<'py, PyAny>) -> PyResult<PathBuf> {
    if let Ok(path) = source.extract::<String>() {
        return Ok(PathBuf::from(path));
    }
    if let Ok(path) = source.extract::<PathBuf>() {
        return Ok(path);
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "path must be a str or os.PathLike",
    ))
}

/// Build a boxed BufRead from a source, for the generic bio reader types.
pub(crate) fn source_reader(source: &Source) -> PyResult<Box<dyn io::BufRead>> {
    match source {
        Source::Path(path) => {
            let file = io::BufReader::new(
                std::fs::File::open(&path).map_err(|source_err| {
                    PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                        "failed to open {}: {}",
                        path.display(),
                        source_err
                    ))
                })?,
            );
            Ok(Box::new(file))
        }
        Source::Bytes(bytes) => Ok(Box::new(io::Cursor::new(bytes.clone()))),
    }
}

/// Build a `PyErr` (`ValueError`) from any error that implements `Display`.
pub(crate) fn py_err(error: impl std::fmt::Display) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(error.to_string())
}

/// Copy a buffer into an owned `Vec<u8>`.
pub(crate) fn buffer_to_vec<'py>(py: Python<'py>, buf: &PyBuffer<u8>) -> PyResult<Vec<u8>> {
    let slice = buf.as_slice(py).ok_or_else(|| {
        PyErr::new::<pyo3::exceptions::PyTypeError, _>("buffer must be C-contiguous")
    })?;
    let mut out = Vec::with_capacity(slice.len());
    for cell in slice {
        out.push(cell.get());
    }
    Ok(out)
}
