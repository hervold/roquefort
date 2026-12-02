"""Tests for the BED IO wrapper.

These mirror the Rust tests in rust-bio's ``src/io/bed/bed.rs`` and
``src/io/bed/common.rs``, keeping the same test names and assertions where
possible.
"""

import pytest

from roquefort import BedReader, BedRecord, BedWriter

BED_FILE = b"1\t5\t5000\tname1\tup\n2\t3\t5005\tname2\tup\n"

BED_FILE_COMMENT = b"# this line should be ignored\n1\t5\t5000\tname1\tup\n# and this one as well\n2\t3\t5005\tname2\tup\n"

BED_FILE_COMPACT = b"1\t5\t5000\n2\t3\t5005\n"


class TestBedReader:
    def test_reader(self):
        records = BedReader(BED_FILE).records()
        assert len(records) == 2
        assert records[0].chrom == "1"
        assert records[0].start == 5
        assert records[0].end == 5000
        assert records[0].name == "name1"
        assert records[0].score == "up"
        assert records[1].chrom == "2"
        assert records[1].start == 3
        assert records[1].end == 5005
        assert records[1].name == "name2"
        assert records[1].score == "up"

    def test_reader_with_comment(self):
        records = BedReader(BED_FILE_COMMENT).records()
        assert len(records) == 2
        assert records[0].name == "name1"
        assert records[1].name == "name2"

    def test_reader_compact(self):
        records = BedReader(BED_FILE_COMPACT).records()
        assert len(records) == 2
        assert records[0].name is None
        assert records[0].score is None
        assert records[0].strand is None

    def test_reader_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            BedReader("/I/dont/exist.bed").records()


class TestBedRecord:
    def test_record_with_attrs(self):
        record = BedRecord("chr1", 10, 20, "name1", "5", "+")
        assert record.chrom == "chr1"
        assert record.start == 10
        assert record.end == 20
        assert record.name == "name1"
        assert record.score == "5"
        assert record.strand == "+"
        assert record.aux == ["name1", "5", "+"]

    def test_record_defaults(self):
        record = BedRecord()
        assert record.chrom == ""
        assert record.start == 0
        assert record.end == 0
        assert record.name is None
        assert record.score is None
        assert record.strand is None
        assert record.aux == []

    def test_record_repr(self):
        record = BedRecord("chr1", 10, 20, "name1", "5", "+")
        assert repr(record) == 'BedRecord(chrom="chr1", start=10, end=20, name="name1", score="5", strand="+")'

    def test_record_eq(self):
        a = BedRecord("chr1", 10, 20, "name1", "5", "+")
        b = BedRecord("chr1", 10, 20, "name1", "5", "+")
        assert a == b
        c = BedRecord("chr1", 10, 20, "name2", "5", "+")
        assert a != c

    def test_record_setters(self):
        record = BedRecord("chr1", 10, 20)
        record.chrom = "chr2"
        record.start = 30
        record.end = 40
        record.name = "name1"
        record.score = "5"
        record.strand = "-"
        assert record.chrom == "chr2"
        assert record.start == 30
        assert record.end == 40
        assert record.name == "name1"
        assert record.score == "5"
        assert record.strand == "-"

    def test_aux_wins_over_convenience(self):
        record = BedRecord("chr1", 10, 20, aux=["a", "b", "c"])
        assert record.aux == ["a", "b", "c"]
        assert record.name == "a"
        assert record.score == "b"
        assert record.strand == "c"

    def test_aux_and_convenience_raises(self):
        with pytest.raises(ValueError):
            BedRecord("chr1", 10, 20, name="n", aux=["a"])

    def test_aux_setter(self):
        record = BedRecord("chr1", 10, 20)
        record.aux = ["a", "b", "c"]
        assert record.aux == ["a", "b", "c"]
        record.aux = ["x"]
        assert record.aux == ["x"]

    def test_push_aux(self):
        record = BedRecord("chr1", 10, 20, aux=["a"])
        record.push_aux("b")
        assert record.aux == ["a", "b"]

    def test_invalid_strand_raises(self):
        with pytest.raises(ValueError):
            BedRecord("chr1", 10, 20, strand="x")
        record = BedRecord("chr1", 10, 20)
        with pytest.raises(ValueError):
            record.strand = "x"


class TestBedWriter:
    def test_write_and_close(self, tmp_path):
        path = tmp_path / "out.bed"
        with BedWriter(str(path)) as writer:
            writer.write(BedRecord("chr1", 10, 20, "name1", "5", "+"))
        content = path.read_bytes()
        assert content == b"chr1\t10\t20\tname1\t5\t+\n"

    def test_closed_writer_raises(self, tmp_path):
        path = tmp_path / "out.bed"
        writer = BedWriter(str(path))
        writer.close()
        with pytest.raises(ValueError):
            writer.write(BedRecord("chr1", 10, 20))
