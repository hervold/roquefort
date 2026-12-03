// Copyright 2025 Roquefort contributors.
// Licensed under the MIT license (http://opensource.org/licenses/MIT)
// This file may not be copied, modified, or distributed
// except according to those terms.

//! roquefort — a Pythonic wrapper for the rust-bio bioinformatics library.

mod alphabets;
mod alignment;
mod data_structures;
mod errors;
mod io;
mod pattern_matching;
mod pssm;
mod scores;
mod seq;
mod seq_analysis;
mod stats;

use pyo3::prelude::*;

#[pymodule]
fn _roquefort(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pattern_matching::KMP>()?;
    m.add_class::<pattern_matching::Horspool>()?;
    m.add_class::<pattern_matching::ShiftAnd>()?;
    m.add_class::<pattern_matching::BOM>()?;
    m.add_class::<pattern_matching::BNDM>()?;
    m.add_class::<pattern_matching::Ukkonen>()?;
    m.add_class::<pattern_matching::Myers>()?;
    m.add_class::<pattern_matching::MyersBuilder>()?;

    // Alignment
    m.add_class::<alignment::Scoring>()?;
    m.add_class::<alignment::Alignment>()?;
    m.add_class::<alignment::Aligner>()?;
    m.add_class::<alignment::BandedAligner>()?;
    m.add_class::<alignment::poa::PoaAlignment>()?;
    m.add_class::<alignment::poa::POAAligner>()?;
    m.add_class::<alignment::sparse::SparseAlignmentResult>()?;

    m.add_function(wrap_pyfunction!(alignment::distance::hamming, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::simd_hamming, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::levenshtein, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::simd_levenshtein, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::distance::bounded_levenshtein, m)?)?;

    m.add_function(wrap_pyfunction!(alignment::sparse::find_kmer_matches, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::hash_kmers, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::lcskpp, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::sdpkpp, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::sdpkpp_union_lcskpp_path, m)?)?;
    m.add_function(wrap_pyfunction!(alignment::sparse::expand_kmer_matches, m)?)?;

    // Data structures
    m.add_class::<alphabets::Alphabet>()?;
    m.add_class::<data_structures::interval::Interval>()?;
    m.add_class::<data_structures::suffix_array::SampledSuffixArray>()?;
    m.add_class::<data_structures::bwt::Occ>()?;
    m.add_class::<data_structures::wavelet_matrix::WaveletMatrix>()?;
    m.add_class::<data_structures::rank_select::RankSelect>()?;
    m.add_class::<data_structures::bit_tree::MaxBitTree>()?;
    m.add_class::<data_structures::bit_tree::SumBitTree>()?;
    m.add_class::<data_structures::bitenc::BitEnc>()?;
    m.add_class::<data_structures::interpolation_table::InterpolationTable>()?;
    m.add_class::<data_structures::smallints::SmallInts>()?;
    m.add_class::<data_structures::interval_tree::IntervalTree>()?;
    m.add_class::<data_structures::interval_tree::ArrayBackedIntervalTree>()?;
    m.add_class::<data_structures::interval_tree::IntervalEntry>()?;
    m.add_class::<data_structures::qgram_index::QGramIndex>()?;
    m.add_class::<data_structures::qgram_index::Match>()?;
    m.add_class::<data_structures::qgram_index::ExactMatch>()?;
    m.add_class::<data_structures::annot_map::AnnotMap>()?;
    m.add_class::<data_structures::annot_map::AnnotationEntry>()?;
    m.add_class::<data_structures::fmindex::FMIndex>()?;
    m.add_class::<data_structures::fmindex::BackwardSearchResult>()?;
    m.add_class::<data_structures::fmindex::BiInterval>()?;
    m.add_class::<data_structures::fmindex::Smem>()?;
    m.add_class::<data_structures::fmindex::FMDIndex>()?;

    m.add_function(wrap_pyfunction!(data_structures::suffix_array::suffix_array, m)?)?;
    m.add_function(wrap_pyfunction!(data_structures::suffix_array::lcp, m)?)?;
    m.add_function(wrap_pyfunction!(data_structures::suffix_array::shortest_unique_substrings, m)?)?;
    m.add_function(wrap_pyfunction!(data_structures::suffix_array::sampled_suffix_array, m)?)?;

    // IO
    m.add_class::<io::fasta::FastaRecord>()?;
    m.add_class::<io::fasta::FastaReader>()?;
    m.add_class::<io::fasta::FastaWriter>()?;
    m.add_class::<io::fastq::FastqRecord>()?;
    m.add_class::<io::fastq::FastqReader>()?;
    m.add_class::<io::fastq::FastqWriter>()?;
    m.add_class::<io::fastx::FastxRecord>()?;
    m.add_class::<io::fastx::FastxReader>()?;
    m.add_class::<io::gff::GffRecord>()?;
    m.add_class::<io::gff::GffReader>()?;
    m.add_class::<io::gff::GffWriter>()?;
    m.add_class::<io::bed::BedRecord>()?;
    m.add_class::<io::bed::BedReader>()?;
    m.add_class::<io::bed::BedWriter>()?;
    m.add_class::<io::bedpe::BedpeRecord>()?;
    m.add_class::<io::bedpe::BedpeReader>()?;
    m.add_class::<io::bedpe::BedpeWriter>()?;
    m.add_class::<io::newick::NewickTree>()?;
    m.add_function(wrap_pyfunction!(data_structures::bwt::bwt, m)?)?;
    m.add_function(wrap_pyfunction!(data_structures::bwt::invert_bwt, m)?)?;
    m.add_function(wrap_pyfunction!(data_structures::bwt::less, m)?)?;
    m.add_function(wrap_pyfunction!(data_structures::bwt::bwtfind, m)?)?;

    // Alphabets: DNA/RNA/protein constructors + IUPAC utilities
    m.add_function(wrap_pyfunction!(alphabets::dna_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::dna_n_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::dna_iupac_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::rna_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::rna_n_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::rna_iupac_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::protein_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::protein_iupac_alphabet, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::dna_complement, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::dna_revcomp, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::dna_iupac_mask, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::rna_complement, m)?)?;
    m.add_function(wrap_pyfunction!(alphabets::rna_revcomp, m)?)?;

    // Sequence analysis
    m.add_function(wrap_pyfunction!(seq_analysis::gc_content, m)?)?;
    m.add_function(wrap_pyfunction!(seq_analysis::gc3_content, m)?)?;
    m.add_function(wrap_pyfunction!(seq_analysis::tm_nn, m)?)?;
    m.add_class::<seq_analysis::NnTablePy>()?;
    m.add_class::<seq_analysis::DeTablePy>()?;
    m.add_class::<seq_analysis::TmNnParams>()?;
    m.add_class::<seq_analysis::Orf>()?;
    m.add_class::<seq_analysis::OrfFinder>()?;

    // Scores
    m.add_function(wrap_pyfunction!(scores::blosum30, m)?)?;
    m.add_function(wrap_pyfunction!(scores::blosum45, m)?)?;
    m.add_function(wrap_pyfunction!(scores::blosum62, m)?)?;
    m.add_function(wrap_pyfunction!(scores::pam40, m)?)?;
    m.add_function(wrap_pyfunction!(scores::pam120, m)?)?;
    m.add_function(wrap_pyfunction!(scores::pam200, m)?)?;
    m.add_function(wrap_pyfunction!(scores::pam250, m)?)?;

    // PSSM
    m.add_class::<pssm::DNAMotif>()?;
    m.add_class::<pssm::ProtMotif>()?;
    m.add_class::<pssm::ScoredPos>()?;

    // Stats
    m.add_function(wrap_pyfunction!(stats::combinations, m)?)?;
    m.add_function(wrap_pyfunction!(stats::combinations_with_repl, m)?)?;
    m.add_function(wrap_pyfunction!(stats::scaled_combinations, m)?)?;
    m.add_function(wrap_pyfunction!(stats::expected_fdr, m)?)?;
    m.add_class::<stats::BayesFactor>()?;
    m.add_class::<stats::HMM>()?;

    Ok(())
}
