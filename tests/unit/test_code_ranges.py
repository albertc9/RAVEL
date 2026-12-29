from fractions import Fraction
from itertools import product
from math import floor

import pytest

from ravel_hls.analysis.ranges import CodeRange, cast_range, monotonic_cast, type_range
from ravel_hls.domain.graph import NumericType


def fixed(width, integer, *, signed=True, rounding="TRN", saturation="WRAP"):
    return NumericType("fixed", width, integer, signed, rounding, saturation)


def reference_cast(code, source, target):
    """The cast of one value, written from the definition of the modes."""
    value = Fraction(code) / Fraction(2) ** (source.width - source.integer) * Fraction(2) ** (target.width - target.integer)
    if target.rounding == "TRN":
        rounded = floor(value)
    elif target.rounding == "RND":
        rounded = floor(value + Fraction(1, 2))
    else:
        rounded = round(value)
    bounds = type_range(target)
    if target.saturation == "WRAP":
        wrapped = rounded % (1 << target.width)
        return wrapped - (1 << target.width) if wrapped > bounds.high else wrapped
    low = -bounds.high if target.saturation == "SAT_SYM" and target.signed else bounds.low
    return min(max(rounded, low), bounds.high)


@pytest.mark.parametrize("signed,rounding,saturation", list(product(
    (True, False), ("TRN", "RND", "RND_CONV"), ("WRAP", "SAT", "SAT_SYM"))))
def test_a_cast_is_monotonic_exactly_when_it_keeps_the_order_of_the_values(signed, rounding, saturation):
    source = fixed(7, 3)
    for width, integer in ((4, 1), (5, 3), (8, 4), (3, 3), (7, 2)):
        target = fixed(width, integer, signed=signed, rounding=rounding, saturation=saturation)
        for values in (type_range(source), CodeRange(0, 63), CodeRange(0, 9), CodeRange(-5, 3)):
            codes = [reference_cast(code, source, target) for code in range(values.low, values.high + 1)]
            found = monotonic_cast(source, values, target)
            if found is None:
                assert saturation == "WRAP"
                exact = fixed(40, 40 - (width - integer), rounding=rounding)
                assert codes != [reference_cast(code, source, exact) for code in range(values.low, values.high + 1)]
            else:
                assert codes == sorted(codes)
                assert (min(codes), max(codes)) == (found.low, found.high)
            covered = cast_range(source, values, target)
            assert covered.low <= min(codes) and max(codes) <= covered.high


def test_an_unknown_rounding_mode_is_never_assumed_monotonic():
    assert monotonic_cast(fixed(8, 4), CodeRange(0, 9), fixed(4, 4, rounding="RND_ZERO")) is None


@pytest.mark.parametrize("low,high,bits,signed", [(0, 7, 3, False), (0, 0, 1, False), (-8, 7, 4, True), (-1, 7, 4, True), (-9, 0, 5, True)])
def test_the_width_of_a_range_is_its_smallest_code(low, high, bits, signed):
    values = CodeRange(low, high)
    assert (values.bits, values.signed) == (bits, signed)
