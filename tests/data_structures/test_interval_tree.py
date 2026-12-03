"""Tests for the interval tree wrappers.

Mirrors the Rust tests in ``rust-bio/src/data_structures/interval_tree/``.
"""

import pytest

from roquefort import ArrayBackedIntervalTree, IntervalTree


def make_entry_tuples(intervals):
    return [(s, e, f"{s}:{e}") for s, e in intervals]


def assert_intersections(tree, target, expected_results):
    target_start, target_end = target
    actual = tree.find(target_start, target_end)
    actual_entries = sorted((e.start(), e.end(), e.data()) for e in actual)
    expected_entries = sorted(make_entry_tuples(expected_results))
    assert actual_entries == expected_entries


def insert_and_validate(tree, start, end):
    tree.insert(start, end, f"{start}:{end}")


class TestAVLIntervalTree:
    def test_insertion_and_intersection(self):
        tree = IntervalTree()
        assert tree.find(1, 2) == []
        tree.insert(50, 51, "50:51")
        assert tree.find(49, 50) == []
        assert_intersections(tree, (49, 55), [(50, 51)])
        assert tree.find(51, 55) == []
        assert tree.find(52, 55) == []
        assert tree.find(40, 45) == []
        insert_and_validate(tree, 80, 81)
        assert_intersections(tree, (80, 83), [(80, 81)])
        assert_intersections(tree, (1, 100), [(50, 51), (80, 81)])
        assert tree.find(82, 83) == []
        insert_and_validate(tree, 30, 35)
        assert_intersections(tree, (25, 33), [(30, 35)])
        assert_intersections(tree, (1, 100), [(30, 35), (50, 51), (80, 81)])
        assert tree.find(42, 43) == []
        assert tree.find(35, 36) == []
        assert tree.find(22, 29) == []
        insert_and_validate(tree, 70, 77)
        assert_intersections(tree, (75, 79), [(70, 77)])
        assert_intersections(tree, (1, 100), [(30, 35), (50, 51), (70, 77), (80, 81)])
        assert tree.find(62, 68) == []
        assert_intersections(tree, (75, 77), [(70, 77)])
        assert tree.find(78, 79) == []
        assert_intersections(tree, (49, 51), [(50, 51)])
        assert_intersections(tree, (49, 55), [(50, 51)])
        assert tree.find(51, 55) == []
        assert tree.find(52, 55) == []
        assert tree.find(40, 45) == []
        insert_and_validate(tree, 101, 102)
        insert_and_validate(tree, 103, 104)
        insert_and_validate(tree, 105, 106)
        insert_and_validate(tree, 107, 108)
        insert_and_validate(tree, 111, 112)
        insert_and_validate(tree, 113, 114)
        insert_and_validate(tree, 115, 116)
        insert_and_validate(tree, 117, 118)
        insert_and_validate(tree, 119, 129)
        assert tree.find(112, 113) == []
        assert tree.find(108, 109) == []
        assert_intersections(tree, (106, 108), [(107, 108)])
        assert_intersections(tree, (1, 100), [(30, 35), (50, 51), (70, 77), (80, 81)])
        assert_intersections(tree, (1, 101), [(30, 35), (50, 51), (70, 77), (80, 81)])
        assert_intersections(
            tree, (1, 102), [(30, 35), (50, 51), (70, 77), (80, 81), (101, 102)]
        )
        assert_intersections(
            tree,
            (100, 200),
            [(101, 102), (103, 104), (105, 106), (107, 108), (111, 112), (113, 114), (115, 116), (117, 118), (119, 129)],
        )

    def test_insertion_and_intersection_2(self):
        tree = IntervalTree()
        k = 10
        for i in range(100, 200):
            insert_and_validate(tree, i, i + k)
        for i in range(90, 210):
            # "random" interval length varying between 0.5 * k and 1.5 * k
            l = k // 2 + i % k
            lower_bound = i
            upper_bound = i + l
            smallest_start = max(lower_bound - k + 1, 100)
            largest_start = min(upper_bound, 200)
            expected = [(j, j + k) for j in range(smallest_start, largest_start)]
            assert_intersections(tree, (lower_bound, upper_bound), expected)

    def test_zero_width_ranges(self):
        tree = IntervalTree()
        tree.insert(10, 10, "10:10")
        assert tree.find(5, 15) == []
        assert tree.find(10, 10) == []

        tree.insert(50, 60, "50:60")
        assert tree.find(55, 55) == []

    def test_find_mut_returns_same_entries(self):
        tree = IntervalTree()
        tree.insert(10, 20, "10:20")
        tree.insert(30, 40, "30:40")
        entries = tree.find_mut(15, 25)
        assert [e.data() for e in entries] == ["10:20"]

    def test_len_and_init_items(self):
        tree = IntervalTree([(10, 20, "a"), (30, 40, "b")])
        assert len(tree) == 2
        assert tree.find(0, 100)[0].data() in ("a", "b")

    def test_insert_invalid_interval(self):
        tree = IntervalTree()
        with pytest.raises(ValueError):
            tree.insert(20, 10, "bad")
        with pytest.raises(ValueError):
            tree.find(20, 10)


class TestArrayBackedIntervalTree:
    def test_example(self):
        tree = ArrayBackedIntervalTree()
        tree.insert(12, 34, 0)
        tree.insert(0, 23, 1)
        tree.insert(34, 56, 2)
        tree.index()
        overlap = tree.find(22, 25)

        entries = [(e.start(), e.end(), e.data()) for e in overlap]
        assert entries == [(0, 23, 1), (12, 34, 0)]

    def test_disjoint_two_element_search(self):
        tree = ArrayBackedIntervalTree()
        tree.insert(12, 34, 0)
        tree.insert(40, 56, 1)
        tree.index()
        overlap = tree.find(40, 41)

        entries = [(e.start(), e.end(), e.data()) for e in overlap]
        assert entries == [(40, 56, 1)]

    def test_find_before_index_raises(self):
        tree = ArrayBackedIntervalTree()
        tree.insert(1, 2, "a")
        with pytest.raises(ValueError):
            tree.find(0, 10)

    def test_insert_after_index_requires_reindex(self):
        tree = ArrayBackedIntervalTree()
        tree.insert(1, 2, "a")
        tree.index()
        tree.insert(3, 4, "b")
        # After inserting, the index is stale: find must raise.
        with pytest.raises(ValueError):
            tree.find(0, 10)
        tree.index()
        entries = tree.find(0, 10)
        assert len(entries) == 2

    def test_init_items_indexes_automatically(self):
        tree = ArrayBackedIntervalTree([(1, 2, "a"), (3, 4, "b")])
        entries = tree.find(0, 10)
        assert len(entries) == 2

    def test_len(self):
        tree = ArrayBackedIntervalTree([(1, 2, "a"), (3, 4, "b")])
        assert len(tree) == 2
        assert tree.len() == 2

    def test_insert_invalid_interval(self):
        tree = ArrayBackedIntervalTree()
        with pytest.raises(ValueError):
            tree.insert(20, 10, "bad")
