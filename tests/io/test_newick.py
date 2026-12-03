"""Tests for the NEWICK IO wrapper.

These mirror the doc examples in rust-bio's ``src/io/newick.rs``.
"""

import pytest

from roquefort import NewickTree


class TestNewickTree:
    def test_from_string(self):
        tree = NewickTree.from_string("(A:0.1,B:0.2,(C:0.3,D:0.4)E:0.5)F;")
        assert tree.num_nodes() == 6
        assert tree.num_edges() == 5
        assert set(tree.nodes()) == {"A", "B", "C", "D", "E", "F"}

    def test_taxa(self):
        tree = NewickTree.from_string("(A:0.1,B:0.2,(C:0.3,D:0.4)E:0.5)F;")
        assert set(tree.taxa()) == {"A", "B", "C", "D"}

    def test_root(self):
        tree = NewickTree.from_string("(A:0.1,B:0.2,(C:0.3,D:0.4)E:0.5)F;")
        assert tree.root() == "F"

    def test_edges(self):
        tree = NewickTree.from_string("(A:0.1,B:0.2,(C:0.3,D:0.4)E:0.5)F;")
        edges = tree.edges()
        assert len(edges) == 5
        # Every edge has a parent and child; the root edge parent is F.
        for parent, child, length in edges:
            assert parent is not None
            assert child is not None
            assert length is None or length >= 0.0

    def test_from_string_invalid(self):
        with pytest.raises(ValueError):
            NewickTree.from_string("(A:0.1,B:0.2")

    def test_from_file_path_doesnt_exist_returns_err(self):
        with pytest.raises(ValueError):
            NewickTree.from_file("does-not-exist.nwk")

    def test_repr(self):
        tree = NewickTree.from_string("(A:0.1,B:0.2)F;")
        assert "NewickTree" in repr(tree)

    def test_simple_tree(self):
        tree = NewickTree.from_string("(A:0.1,B:0.2);")
        assert tree.num_nodes() == 3
        assert tree.num_edges() == 2
        assert set(tree.taxa()) == {"A", "B"}
        assert tree.root() == "N/A"
