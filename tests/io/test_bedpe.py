"""Tests for the BEDPE IO wrapper.

These mirror the Rust tests in rust-bio's ``src/io/bedpe.rs``, keeping the
same test names and assertions where possible.
"""

import pytest

from roquefort import BedpeReader, BedpeRecord, BedpeWriter

BEDPE_FILE = b"1\t5\t5000\t1\t6000\t10000\tname1\tup\t-\t+\n2\t3\t5005\t2\t10\t5500\tname2\tup\t.\t.\n"

BEDPE_FILE_COMMENT = b"# this line should be ignored\n1\t5\t5000\t1\t6000\t10000\tname1\tup\n# and this one as well\n2\t3\t5005\t2\t10\t5500\tname2\tup\n"

BEDPE_FILE_COMPACT = b"1\t5\t5000\t1\t6000\t10000\n2\t3\t5005\t2\t10\t5500\n"


class TestBedpeReader:
    def test_reader(self):
        records = BedpeReader(BEDPE_FILE).records()
        assert len(records) == 2

        assert records[0].chrom1 == "1"
        assert records[0].chrom2 == "1"
        assert records[0].start1 == 5
        assert records[0].start2 == 6000
        assert records[0].end1 == 5000
        assert records[0].end2 == 10000
        assert records[0].name == "name1"
        assert records[0].score == "up"
        assert records[0].strand1 == "-"
        assert records[0].strand2 == "+"

        assert records[1].chrom1 == "2"
        assert records[1].chrom2 == "2"
        assert records[1].start1 == 3
        assert records[1].start2 == 10
        assert records[1].end1 == 5005
        assert records[1].end2 == 5500
        assert records[1].name == "name2"
        assert records[1].score == "up"
        assert records[1].strand1 == "."
        assert records[1].strand2 == "."

    def test_reader_with_comment(self):
        records = BedpeReader(BEDPE_FILE_COMMENT).records()
        assert len(records) == 2
        assert records[0].name == "name1"
        assert records[1].name == "name2"

    def test_reader_compact(self):
        records = BedpeReader(BEDPE_FILE_COMPACT).records()
        assert len(records) == 2
        assert records[0].name is None
        assert records[0].score is None
        assert records[0].strand1 is None
        assert records[0].strand2 is None

    def test_reader_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            BedpeReader("/I/dont/exist.bedpe").records()


class TestBedpeRecord:
    def test_record_with_attrs(self):
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, "name1", "5", "+", "-")
        assert record.chrom1 == "chr1"
        assert record.start1 == 10
        assert record.end1 == 20
        assert record.chrom2 == "chr2"
        assert record.start2 == 30
        assert record.end2 == 40
        assert record.name == "name1"
        assert record.score == "5"
        assert record.strand1 == "+"
        assert record.strand2 == "-"
        assert record.aux == ["name1", "5", "+", "-"]

    def test_record_defaults(self):
        record = BedpeRecord()
        assert record.chrom1 == ""
        assert record.start1 == 0
        assert record.end1 == 0
        assert record.chrom2 == ""
        assert record.start2 == 0
        assert record.end2 == 0
        assert record.name is None
        assert record.score is None
        assert record.strand1 is None
        assert record.strand2 is None
        assert record.aux == []

    def test_record_repr(self):
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, "name1", "5", "+", "-")
        assert repr(record) == 'BedpeRecord(chrom1="chr1", start1=10, end1=20, chrom2="chr2", start2=30, end2=40, name="name1", score="5", strand1="+", strand2="-")'

    def test_record_eq(self):
        a = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, "name1", "5", "+", "-")
        b = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, "name1", "5", "+", "-")
        assert a == b
        c = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, "name2", "5", "+", "-")
        assert a != c

    def test_record_setters(self):
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40)
        record.chrom1 = "chr3"
        record.start1 = 15
        record.end1 = 25
        record.chrom2 = "chr4"
        record.start2 = 35
        record.end2 = 45
        record.name = "name1"
        record.score = "5"
        record.strand1 = "+"
        record.strand2 = "-"
        assert record.chrom1 == "chr3"
        assert record.start1 == 15
        assert record.end1 == 25
        assert record.chrom2 == "chr4"
        assert record.start2 == 35
        assert record.end2 == 45
        assert record.name == "name1"
        assert record.score == "5"
        assert record.strand1 == "+"
        assert record.strand2 == "-"

    def test_aux_wins_over_convenience(self):
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, aux=["a", "b", "c", "d"])
        assert record.aux == ["a", "b", "c", "d"]
        assert record.name == "a"
        assert record.score == "b"
        assert record.strand1 == "c"
        assert record.strand2 == "d"

    def test_aux_and_convenience_raises(self):
        with pytest.raises(ValueError):
            BedpeRecord("chr1", 10, 20, "chr2", 30, 40, name="n", aux=["a"])

    def test_aux_setter(self):
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40)
        record.aux = ["a", "b"]
        assert record.aux == ["a", "b"]

    def test_push_aux(self):
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40, aux=["a"])
        record.push_aux("b")
        assert record.aux == ["a", "b"]

    def test_invalid_strand_raises(self):
        with pytest.raises(ValueError):
            BedpeRecord("chr1", 10, 20, "chr2", 30, 40, strand1="x")
        record = BedpeRecord("chr1", 10, 20, "chr2", 30, 40)
        with pytest.raises(ValueError):
            record.strand2 = "x"


class TestBedpeWriter:
    def test_write_and_close(self, tmp_path):
        path = tmp_path / "out.bedpe"
        with BedpeWriter(str(path)) as writer:
            writer.write(BedpeRecord("chr1", 10, 20, "chr2", 30, 40, "name1", "5", "+", "-"))
        content = path.read_bytes()
        assert content == b"chr1\t10\t20\tchr2\t30\t40\tname1\t5\t+\t-\n"

    def test_closed_writer_raises(self, tmp_path):
        path = tmp_path / "out.bedpe"
        writer = BedpeWriter(str(path))
        writer.close()
        with pytest.raises(ValueError):
            writer.write(BedpeRecord("chr1", 10, 20, "chr2", 30, 40))
