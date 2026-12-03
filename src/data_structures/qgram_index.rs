// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! Pythonic wrapper for the rust-bio `QGramIndex`.

use pyo3::prelude::*;

use crate::errors::err;
use crate::seq::Seq;

/// An interval, consisting of a start and stop position (the latter exclusive).
///
/// Shared with the fmindex module (`roquefort.Interval`).
use crate::data_structures::interval::Interval;

/// A match between the pattern and the text.
#[pyclass(name = "Match", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    pattern: Interval,
    text: Interval,
    count: usize,
}

#[pymethods]
impl Match {
    /// The pattern interval.
    fn pattern(&self) -> Interval {
        self.pattern.clone()
    }

    /// The text interval.
    fn text(&self) -> Interval {
        self.text.clone()
    }

    /// The number of q-grams in common.
    fn count(&self) -> usize {
        self.count
    }

    fn __repr__(&self) -> String {
        format!(
            "Match(pattern={:?}, text={:?}, count={})",
            self.pattern, self.text, self.count
        )
    }
}

/// An exact match between the pattern and the text.
#[pyclass(name = "ExactMatch", module = "roquefort")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactMatch {
    pattern: Interval,
    text: Interval,
}

#[pymethods]
impl ExactMatch {
    /// The pattern interval.
    fn pattern(&self) -> Interval {
        self.pattern.clone()
    }

    /// The text interval.
    fn text(&self) -> Interval {
        self.text.clone()
    }

    /// The substring of the text covered by this match.
    fn get_text<'py>(&self, py: Python<'py>, text: Seq) -> PyResult<Bound<'py, PyAny>> {
        let start = self.text.start as usize;
        let end = self.text.end as usize;
        if end > text.bytes.len() {
            return err(format!(
                "match interval [{}, {}) out of range of text of length {}",
                start,
                end,
                text.bytes.len()
            ));
        }
        Seq {
            bytes: text.bytes[start..end].to_vec(),
            echo: text.echo,
        }
        .to_py(py)
    }

    fn __repr__(&self) -> String {
        format!("ExactMatch(pattern={:?}, text={:?})", self.pattern, self.text)
    }
}

/// A classical, flexible q-gram index.
#[pyclass(name = "QGramIndex", module = "roquefort")]
pub struct QGramIndex {
    inner: bio::data_structures::qgram_index::QGramIndex,
    q: u32,
    alphabet: bio::alphabets::Alphabet,
    text: Seq,
}

impl QGramIndex {
    fn validate_text(text: &[u8], alphabet: &bio::alphabets::Alphabet) -> PyResult<()> {
        for &c in text {
            if !alphabet.is_word([c]) {
                return err(format!("symbol {} not in alphabet", c));
            }
        }
        Ok(())
    }

    fn validate_pattern(pattern: &[u8], alphabet: &bio::alphabets::Alphabet) -> PyResult<()> {
        for &c in pattern {
            if !alphabet.is_word([c]) {
                return err(format!("symbol {} not in alphabet", c));
            }
        }
        Ok(())
    }

    fn check_q(q: u32, alphabet: &bio::alphabets::Alphabet) -> PyResult<()> {
        if q == 0 {
            return err("q must be > 0");
        }
        if alphabet.is_empty() {
            return err("alphabet cannot be empty");
        }
        let bits = (alphabet.len() as f32).log2().ceil() as u32;
        if bits as u64 * q as u64 > usize::BITS as u64 {
            return err(format!(
                "q ({}) too large for alphabet of size {} (bits * q > {})",
                q,
                alphabet.len(),
                usize::BITS
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl QGramIndex {
    /// Create a new q-gram index.
    ///
    /// - `q` - the q-gram length (>= 1)
    /// - `text` - the text (bytes)
    /// - `alphabet` - the alphabet of the text
    #[new]
    #[pyo3(signature = (q, text, alphabet))]
    fn new(
        q: u32,
        text: Seq,
        alphabet: &crate::alphabets::Alphabet,
    ) -> PyResult<Self> {
        Self::check_q(q, alphabet.inner())?;
        Self::validate_text(&text.bytes, alphabet.inner())?;
        let inner = bio::data_structures::qgram_index::QGramIndex::new(
            q,
            text.bytes.as_slice(),
            alphabet.inner(),
        );
        Ok(QGramIndex {
            inner,
            q,
            alphabet: alphabet.inner().clone(),
            text,
        })
    }

    /// Create a new q-gram index, only considering q-grams that occur at most
    /// `max_count` times.
    #[staticmethod]
    #[pyo3(signature = (q, text, alphabet, max_count))]
    fn with_max_count(
        q: u32,
        text: Seq,
        alphabet: &crate::alphabets::Alphabet,
        max_count: usize,
    ) -> PyResult<Self> {
        Self::check_q(q, alphabet.inner())?;
        Self::validate_text(&text.bytes, alphabet.inner())?;
        let inner = bio::data_structures::qgram_index::QGramIndex::with_max_count(
            q,
            text.bytes.as_slice(),
            alphabet.inner(),
            max_count,
        );
        Ok(QGramIndex {
            inner,
            q,
            alphabet: alphabet.inner().clone(),
            text,
        })
    }

    /// The used q.
    fn q(&self) -> u32 {
        self.q
    }

    /// Return the text positions with matching q-gram.
    fn qgram_matches(&self, qgram: usize) -> Vec<usize> {
        self.inner.qgram_matches(qgram).to_vec()
    }

    /// Return matches of the given pattern, matching in at least `min_count`
    /// q-grams.
    fn matches(
        &self,
        pattern: Seq,
        min_count: usize,
    ) -> PyResult<Vec<Match>> {
        Self::validate_pattern(&pattern.bytes, &self.alphabet)?;
        let matches = self.inner.matches(&pattern.bytes, min_count);
        Ok(matches
            .into_iter()
            .map(|m| Match {
                pattern: Interval {
                    start: m.pattern.start as i64,
                    end: m.pattern.stop as i64,
                },
                text: Interval {
                    start: m.text.start as i64,
                    end: m.text.stop as i64,
                },
                count: m.count,
            })
            .collect())
    }

    /// Return exact matches (substrings) of the given pattern.
    fn exact_matches(
        &self,
        pattern: Seq,
    ) -> PyResult<Vec<ExactMatch>> {
        Self::validate_pattern(&pattern.bytes, &self.alphabet)?;
        let matches = self.inner.exact_matches(&pattern.bytes);
        Ok(matches
            .into_iter()
            .map(|m| ExactMatch {
                pattern: Interval {
                    start: m.pattern.start as i64,
                    end: m.pattern.stop as i64,
                },
                text: Interval {
                    start: m.text.start as i64,
                    end: m.text.stop as i64,
                },
            })
            .collect())
    }

    /// The text the index was built on.
    fn text<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.text.to_py(py)
    }

    fn __repr__(&self) -> String {
        format!("QGramIndex(q={}, text_len={})", self.q, self.text.bytes.len())
    }
}
