"""Tests for the FASTA IO wrapper.

These mirror the Rust tests in rust-bio's ``src/io/fasta.rs``, keeping the
same test names and assertions where possible.
"""

import pytest

from roquefort import FastaReader, FastaRecord, FastaWriter

FASTA_FILE = b">id desc\nACCGTAGGCTGA\nCCGTAGGCTGAA\nCGTAGGCTGAAA\nGTAGGCTGAAAA\nCCCC\n>id2\nATTGTTGTTTTA\nATTGTTGTTTTA\nATTGTTGTTTTA\nGGGG\n"


class TestFastaReader:
    def test_reader(self):
        records = FastaReader(FASTA_FILE).records()
        assert len(records) == 2

        assert records[0].check() is None
        assert records[0].id == "id"
        assert records[0].desc == "desc"
        assert records[0].seq == b"ACCGTAGGCTGACCGTAGGCTGAACGTAGGCTGAAAGTAGGCTGAAAACCCC"

        assert records[1].check() is None
        assert records[1].id == "id2"
        assert records[1].desc is None
        assert records[1].seq == b"ATTGTTGTTTTAATTGTTGTTTTAATTGTTGTTTTAGGGG"

    def test_reader_wrong_header(self):
        with pytest.raises(ValueError):
            FastaReader(b"!test\nACGTA\n").records()

    def test_reader_no_id(self):
        # An empty header is not an error at read time, but the record fails check().
        records = FastaReader(b">\nACGTA\n").records()
        assert len(records) == 1
        with pytest.raises(ValueError):
            records[0].check()

    def test_reader_non_ascii_sequence(self):
        records = FastaReader(b">id\nACGTA\xE2\x98\xB9AT\n").records()
        assert len(records) == 1
        with pytest.raises(ValueError):
            records[0].check()

    def test_check_record_seq_has_non_iupac_raises_err(self):
        record = FastaRecord("id", None, b"ACGT@A")
        with pytest.raises(ValueError):
            record.check()

    def test_reader_read_fails(self, tmp_path):
        # A directory path cannot be opened as a FASTA file.
        with pytest.raises(ValueError):
            FastaReader(tmp_path).records()

    def test_reader_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            FastaReader("does-not-exist.fa").records()


class TestFastaRecord:
    def test_record_with_attrs_without_description(self):
        record = FastaRecord("id", None, b"ACGT")
        assert record.id == "id"
        assert record.desc is None
        assert record.seq == b"ACGT"
        assert record.is_empty() is False
        assert record.check() is None

    def test_record_with_attrs_with_description(self):
        record = FastaRecord("id", "desc", b"ACGT")
        assert record.id == "id"
        assert record.desc == "desc"
        assert record.seq == b"ACGT"
        assert record.check() is None

    def test_record_repr(self):
        record = FastaRecord("id", "desc", b"ACGT")
        assert repr(record) == 'FastaRecord(id="id", desc="desc", seq="ACGT")'

    def test_record_eq(self):
        assert FastaRecord("id", "desc", b"ACGT") == FastaRecord("id", "desc", b"ACGT")
        assert FastaRecord("id", "desc", b"ACGT") != FastaRecord("id", "desc", b"TGCA")

    def test_record_setters(self):
        record = FastaRecord("id", None, b"ACGT")
        record.id = "id2"
        record.desc = "desc2"
        record.seq = b"TTTT"
        assert record.id == "id2"
        assert record.desc == "desc2"
        assert record.seq == b"TTTT"


class TestFastaWriter:
    def test_write_and_flush(self, tmp_path):
        path = tmp_path / "out.fa"
        writer = FastaWriter(str(path))
        writer.write("id", "desc", b"ACGT")
        writer.write("id2", None, b"TTTT")
        writer.flush()
        writer.close()
        content = path.read_bytes()
        assert content == b">id desc\nACGT\n>id2\nTTTT\n"

    def test_context_manager(self, tmp_path):
        path = tmp_path / "out.fa"
        with FastaWriter(str(path)) as writer:
            writer.write("id", "desc", b"ACGT")
        assert path.read_bytes() == b">id desc\nACGT\n"

    def test_closed_writer_raises(self, tmp_path):
        path = tmp_path / "out.fa"
        writer = FastaWriter(str(path))
        writer.close()
        with pytest.raises(ValueError):
            writer.write("id", None, b"ACGT")

    def test_writer_from_numpy(self, tmp_path):
        import numpy as np

        path = tmp_path / "out.fa"
        writer = FastaWriter(str(path))
        seq = np.frombuffer(b"ACGT", dtype=np.uint8)
        writer.write("id", None, seq)
        writer.close()
        assert path.read_bytes() == b">id\nACGT\n"
