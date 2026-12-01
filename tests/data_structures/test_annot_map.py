"""Tests for the AnnotMap wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/annot_map.rs``.
"""

import pytest

from roquefort import AnnotMap


class TestAnnotMap:
    def test_lookup(self):
        genes = AnnotMap()
        genes.insert("chrX", 461829, 462426, "TMA22")
        genes.insert("chrXI", 334412, 334916, "TMA19")

        hits = genes.find("chrX", 462400, 462500)
        assert [h.data() for h in hits] == ["TMA22"]

        hits = genes.find("chrXI", 334400, 334500)
        assert [h.data() for h in hits] == ["TMA19"]

        hits = genes.find("chrXI", 334916, 335016)
        assert hits == []

        hits = genes.find("chrX", 461729, 461829)
        assert hits == []

        hits = genes.find("chrXI", 462400, 462500)
        assert hits == []

        hits = genes.find("NotFound", 0, 0)
        assert hits == []

    def test_overlaps(self):
        genes = AnnotMap()
        genes.insert("chr01", 1000, 2000, "a")
        genes.insert("chr01", 1300, 2300, "b")
        genes.insert("chr01", 1700, 2700, "c")
        genes.insert("chr01", 2200, 3200, "d")

        hits = genes.find("chr01", 1050, 1150)
        assert sorted(h.data() for h in hits) == ["a"]

        hits = genes.find("chr01", 1450, 1550)
        assert sorted(h.data() for h in hits) == ["a", "b"]

        hits = genes.find("chr01", 1850, 1950)
        assert sorted(h.data() for h in hits) == ["a", "b", "c"]

        hits = genes.find("chr01", 2250, 2350)
        assert sorted(h.data() for h in hits) == ["b", "c", "d"]

        hits = genes.find("chr01", 2650, 2750)
        assert sorted(h.data() for h in hits) == ["c", "d"]

    def test_entry_fields(self):
        genes = AnnotMap()
        genes.insert("chr1", 100, 200, "gene")
        hits = genes.find("chr1", 150, 250)
        assert len(hits) == 1
        h = hits[0]
        assert h.data() == "gene"
        assert h.refid() == "chr1"
        assert h.start() == 100
        assert h.end() == 200
        assert h.interval() == (100, 200)

    def test_len(self):
        genes = AnnotMap()
        assert len(genes) == 0
        genes.insert("chr1", 0, 10, "a")
        genes.insert("chr1", 20, 30, "b")
        genes.insert("chr2", 0, 10, "c")
        assert len(genes) == 3
        assert genes.len() == 3

    def test_invalid_interval(self):
        genes = AnnotMap()
        with pytest.raises(ValueError):
            genes.insert("chr1", 20, 10, "bad")
        with pytest.raises(ValueError):
            genes.find("chr1", 20, 10)
