"""Tests for the InterpolationTable wrapper.

Mirrors the Rust tests in ``rust-bio/src/data_structures/interpolation_table.rs``.
"""

import math

import pytest

from roquefort import InterpolationTable


class TestInterpolationTable:
    def test_interpolation_table(self):
        table = InterpolationTable(0.0, 10.0, 5, lambda x: math.log1p(x))

        for x in [0.02, 0.04, 0.45678686, 0.23875, 1.45345e-6]:
            assert abs(table.get(x) - math.log1p(x)) < 0.00001

    def test_outside_range_falls_back_to_func(self):
        table = InterpolationTable(0.0, 1.0, 5, lambda x: x * x)
        assert table.get(-2.0) == 4.0
        assert table.get(2.0) == 4.0

    def test_min_x_less_than_max_x_required(self):
        with pytest.raises(ValueError):
            InterpolationTable(1.0, 1.0, 5, lambda x: x)
        with pytest.raises(ValueError):
            InterpolationTable(2.0, 1.0, 5, lambda x: x)

    def test_frac_digits_non_negative(self):
        with pytest.raises(ValueError):
            InterpolationTable(0.0, 1.0, -1, lambda x: x)
