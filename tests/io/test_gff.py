"""Tests for the GFF IO wrapper.

These mirror the Rust tests in rust-bio's ``src/io/gff.rs``, keeping the
same test names and assertions where possible.
"""

import pytest

from roquefort import GffReader, GffRecord, GffWriter

GFF_FILE = (
    b"P0A7B8\tUniProtKB\tInitiator methionine\t1\t1\t.\t.\t.\tNote=Removed,Obsolete;ID=test\n"
    b"P0A7B8\tUniProtKB\tChain\t2\t176\t50\t+\t.\tNote=ATP-dependent protease subunit HslV;ID=PRO_0000148105\n"
)

GFF_FILE_WITH_COMMENT = (
    b"#comment\n"
    b"P0A7B8\tUniProtKB\tInitiator methionine\t1\t1\t.\t.\t.\tNote=Removed,Obsolete;ID=test\n"
    b"#comment\n"
    b"P0A7B8\tUniProtKB\tChain\t2\t176\t50\t+\t.\tNote=ATP-dependent protease subunit HslV;ID=PRO_0000148105\n"
)

GTF_FILE = (
    b"P0A7B8\tUniProtKB\tInitiator methionine\t1\t1\t.\t.\t.\tNote Removed;ID test\n"
    b"P0A7B8\tUniProtKB\tChain\t2\t176\t50\t+\t.\tNote ATP-dependent;ID PRO_0000148105\n"
)


class TestGffReader:
    def test_reader_gff3(self):
        records = GffReader(GFF_FILE, "gff3").records()
        assert len(records) == 2

        assert records[0].seqname == "P0A7B8"
        assert records[0].source == "UniProtKB"
        assert records[0].feature_type == "Initiator methionine"
        assert records[0].start == 1
        assert records[0].end == 1
        assert records[0].score is None
        assert records[0].strand == "."
        assert records[0].phase is None
        assert records[0].attributes["ID"] == ["test"]
        assert records[0].attributes["Note"] == ["Removed", "Obsolete"]

        assert records[1].seqname == "P0A7B8"
        assert records[1].source == "UniProtKB"
        assert records[1].feature_type == "Chain"
        assert records[1].start == 2
        assert records[1].end == 176
        assert records[1].score == 50
        assert records[1].strand == "+"
        assert records[1].phase is None
        assert records[1].attributes["ID"] == ["PRO_0000148105"]
        assert records[1].attributes["Note"] == ["ATP-dependent protease subunit HslV"]

    def test_reader_gff3_with_comment(self):
        records = GffReader(GFF_FILE_WITH_COMMENT, "gff3").records()
        assert len(records) == 2
        assert records[0].feature_type == "Initiator methionine"
        assert records[1].feature_type == "Chain"

    def test_reader_gtf(self):
        records = GffReader(GTF_FILE, "gtf2").records()
        assert len(records) == 2
        assert records[0].feature_type == "Initiator methionine"
        assert records[0].attributes["Note"] == ["Removed"]
        assert records[0].attributes["ID"] == ["test"]
        assert records[1].feature_type == "Chain"
        assert records[1].attributes["Note"] == ["ATP-dependent"]
        assert records[1].attributes["ID"] == ["PRO_0000148105"]

    def test_reader_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            GffReader("does-not-exist.gff").records()


class TestGffRecord:
    def test_record_with_attrs(self):
        record = GffRecord("chr1", "src", "gene", 100, 200, 10, "+", 2, {"id": "gene1"})
        assert record.seqname == "chr1"
        assert record.source == "src"
        assert record.feature_type == "gene"
        assert record.start == 100
        assert record.end == 200
        assert record.score == 10
        assert record.strand == "+"
        assert record.phase == 2
        assert record.attributes == {"id": ["gene1"]}

    def test_record_defaults(self):
        record = GffRecord()
        assert record.seqname == ""
        assert record.source == ""
        assert record.feature_type == ""
        assert record.start == 0
        assert record.end == 0
        assert record.score is None
        assert record.strand == "."
        assert record.phase is None
        assert record.attributes == {}

    def test_record_repr(self):
        record = GffRecord("chr1", "src", "gene", 100, 200, 10, "+", 2, {"id": "gene1"})
        assert "seqname='chr1'" in repr(record) or 'seqname="chr1"' in repr(record)

    def test_record_eq(self):
        a = GffRecord("chr1", "src", "gene", 100, 200, 10, "+", 2, {"id": "gene1"})
        b = GffRecord("chr1", "src", "gene", 100, 200, 10, "+", 2, {"id": "gene1"})
        assert a == b
        c = GffRecord("chr1", "src", "gene", 100, 200, 10, "+", 2, {"id": "gene2"})
        assert a != c

    def test_record_setters(self):
        record = GffRecord("chr1", "src", "gene", 100, 200)
        record.seqname = "chr2"
        record.source = "src2"
        record.feature_type = "exon"
        record.start = 50
        record.end = 150
        record.score = 5
        record.strand = "-"
        record.phase = 1
        record.attributes = {"id": "exon1", "tag": ["a", "b"]}
        assert record.seqname == "chr2"
        assert record.source == "src2"
        assert record.feature_type == "exon"
        assert record.start == 50
        assert record.end == 150
        assert record.score == 5
        assert record.strand == "-"
        assert record.phase == 1
        assert record.attributes == {"id": ["exon1"], "tag": ["a", "b"]}

    def test_set_score_none(self):
        record = GffRecord("chr1", "src", "gene", 100, 200, 10)
        record.score = None
        assert record.score is None

    def test_set_phase_none(self):
        record = GffRecord("chr1", "src", "gene", 100, 200, None, None, 2)
        record.phase = None
        assert record.phase is None

    def test_invalid_strand_raises(self):
        record = GffRecord("chr1", "src", "gene", 100, 200)
        with pytest.raises(ValueError):
            record.strand = "x"

    def test_invalid_phase_raises(self):
        record = GffRecord("chr1", "src", "gene", 100, 200)
        with pytest.raises(ValueError):
            record.phase = 3


class TestGffWriter:
    def test_write_and_close(self, tmp_path):
        path = tmp_path / "out.gff"
        with GffWriter(str(path), "gff3") as writer:
            writer.write(GffRecord("chr1", "src", "gene", 100, 200, 10, "+", 2, {"id": "gene1"}))
        content = path.read_bytes()
        assert b"chr1\tsrc\tgene\t100\t200\t10\t+\t2\tid=gene1\n" in content

    def test_closed_writer_raises(self, tmp_path):
        path = tmp_path / "out.gff"
        writer = GffWriter(str(path))
        writer.close()
        with pytest.raises(ValueError):
            writer.write(GffRecord("chr1", "src", "gene", 100, 200))
