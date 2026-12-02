"""Tests for the FASTX IO wrapper.

These mirror the Rust tests in rust-bio's ``src/io/fastx.rs``, keeping the
same test names and assertions where possible.
"""

import pytest

from roquefort import FastxReader, FastxRecord, FastxWriter

FASTA_FILE = b">id desc\nACCGTAGGCTGA\nCCGTAGGCTGAA\nCGTAGGCTGAAA\nGTAGGCTGAAAA\nCCCC\n>id2\nATTGTTGTTTTA\nATTGTTGTTTTA\nATTGTTGTTTTA\nGGGG\n"

FASTQ_FILE = b"@id desc\nACCGTAGGCTGA\n+\nIIIIIIJJJJJJ\n"


class TestFastxReader:
    def test_reader_fasta(self):
        records = FastxReader(FASTA_FILE).records()
        assert len(records) == 2
        assert records[0].kind == "fasta"
        assert records[0].id == "id"
        assert records[0].desc == "desc"
        assert records[0].seq == b"ACCGTAGGCTGACCGTAGGCTGAACGTAGGCTGAAAGTAGGCTGAAAACCCC"
        assert records[0].qual is None
        assert records[1].kind == "fasta"
        assert records[1].id == "id2"

    def test_reader_fastq(self):
        records = FastxReader(FASTQ_FILE).records()
        assert len(records) == 1
        record = records[0]
        assert record.kind == "fastq"
        assert record.id == "id"
        assert record.desc == "desc"
        assert record.seq == b"ACCGTAGGCTGA"
        assert record.qual == b"IIIIIIJJJJJJ"

    def test_reader_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            FastxReader("does-not-exist.fx").records()


class TestFastxRecord:
    def test_record_with_attrs_fasta(self):
        record = FastxRecord("id", "desc", b"ACGT")
        assert record.kind == "fasta"
        assert record.id == "id"
        assert record.desc == "desc"
        assert record.seq == b"ACGT"
        assert record.qual is None
        assert record.check() is None

    def test_record_with_attrs_fastq(self):
        record = FastxRecord("id", "desc", b"ACGT", b"IIII")
        assert record.kind == "fastq"
        assert record.qual == b"IIII"
        assert record.check() is None

    def test_fasta_with_qual_raises(self):
        with pytest.raises(ValueError):
            FastxRecord("id", "desc", b"ACGT", b"IIII", kind="fasta")

    def test_to_fasta(self):
        record = FastxRecord("id", "desc", b"ACGT", b"IIII")
        fasta = record.to_fasta()
        assert fasta.id == "id"
        assert fasta.desc == "desc"
        assert fasta.seq == b"ACGT"

    def test_to_fastq(self):
        record = FastxRecord("id", "desc", b"ACGT")
        fastq = record.to_fastq(default_qual=33)
        assert fastq.id == "id"
        assert fastq.desc == "desc"
        assert fastq.seq == b"ACGT"
        assert fastq.qual == b"!!!!"

    def test_to_fastq_existing_qual(self):
        record = FastxRecord("id", "desc", b"ACGT", b"IIII")
        fastq = record.to_fastq()
        assert fastq.qual == b"IIII"


class TestFastxWriter:
    def test_write_and_flush(self, tmp_path):
        path = tmp_path / "out.fx"
        writer = FastxWriter(str(path))
        writer.write(FastxRecord("id", "desc", b"ACGT"))
        writer.flush()
        writer.close()
        content = path.read_bytes()
        assert content == b">id desc\nACGT\n"

    def test_write_fastq_record(self, tmp_path):
        path = tmp_path / "out.fx"
        with FastxWriter(str(path)) as writer:
            writer.write(FastxRecord("id", "desc", b"ACGT", b"IIII"))
        assert path.read_bytes() == b"@id desc\nACGT\n+\nIIII\n"

    def test_context_manager(self, tmp_path):
        path = tmp_path / "out.fx"
        with FastxWriter(str(path)) as writer:
            writer.write(FastxRecord("id", None, b"ACGT"))
        assert path.read_bytes() == b">id\nACGT\n"

    def test_closed_writer_raises(self, tmp_path):
        path = tmp_path / "out.fx"
        writer = FastxWriter(str(path))
        writer.close()
        with pytest.raises(ValueError):
            writer.write(FastxRecord("id", None, b"ACGT"))

    def test_mix_kinds_raises(self, tmp_path):
        path = tmp_path / "out.fx"
        with pytest.raises(ValueError):
            with FastxWriter(str(path)) as writer:
                writer.write(FastxRecord("id", None, b"ACGT"))
                writer.write(FastxRecord("id2", None, b"ACGT", b"IIII"))

    def test_write_requires_record(self, tmp_path):
        path = tmp_path / "out.fx"
        writer = FastxWriter(str(path))
        with pytest.raises(TypeError):
            writer.write("id")
        writer.close()
