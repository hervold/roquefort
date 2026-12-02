"""Tests for the FASTQ IO wrapper.

These mirror the Rust tests in rust-bio's ``src/io/fastq.rs``, keeping the
same test names and assertions where possible.
"""

import pytest

from roquefort import FastqReader, FastqRecord, FastqWriter

FASTQ_FILE = b"@id desc\nACCGTAGGCTGA\n+\nIIIIIIJJJJJJ\n"


class TestFastqReader:
    def test_reader(self):
        records = FastqReader(FASTQ_FILE).records()
        assert len(records) == 1
        record = records[0]
        assert record.check() is None
        assert record.id == "id"
        assert record.desc == "desc"
        assert record.seq == b"ACCGTAGGCTGA"
        assert record.qual == b"IIIIIIJJJJJJ"

    def test_reader_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            FastqReader("does-not-exist.fq").records()


class TestFastqRecord:
    def test_record_with_attrs(self):
        record = FastqRecord("id", "desc", b"ACGT", b"IIII")
        assert record.id == "id"
        assert record.desc == "desc"
        assert record.seq == b"ACGT"
        assert record.qual == b"IIII"
        assert record.is_empty() is False
        assert record.check() is None

    def test_record_check_qual_length_mismatch(self):
        record = FastqRecord("id", None, b"ACGT", b"III")
        with pytest.raises(ValueError):
            record.check()

    def test_record_repr(self):
        record = FastqRecord("id", "desc", b"ACGT", b"IIII")
        assert repr(record) == 'FastqRecord(id="id", desc="desc", seq="ACGT", qual="IIII")'

    def test_record_eq(self):
        assert FastqRecord("id", "desc", b"ACGT", b"IIII") == FastqRecord("id", "desc", b"ACGT", b"IIII")
        assert FastqRecord("id", "desc", b"ACGT", b"IIII") != FastqRecord("id", "desc", b"ACGT", b"JJJJ")


class TestFastqWriter:
    def test_write_and_flush(self, tmp_path):
        path = tmp_path / "out.fq"
        writer = FastqWriter(str(path))
        writer.write("id", "desc", b"ACGT", b"IIII")
        writer.flush()
        writer.close()
        content = path.read_bytes()
        assert content == b"@id desc\nACGT\n+\nIIII\n"

    def test_context_manager(self, tmp_path):
        path = tmp_path / "out.fq"
        with FastqWriter(str(path)) as writer:
            writer.write("id", None, b"ACGT", b"IIII")
        assert path.read_bytes() == b"@id\nACGT\n+\nIIII\n"

    def test_closed_writer_raises(self, tmp_path):
        path = tmp_path / "out.fq"
        writer = FastqWriter(str(path))
        writer.close()
        with pytest.raises(ValueError):
            writer.write("id", None, b"ACGT", b"IIII")
