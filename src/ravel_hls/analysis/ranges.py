"""Exact integer code ranges of fixed-point values through casts, rectification and pooling."""

from dataclasses import dataclass

from ..domain.graph import NumericType
from ..domain.temporal import TemporalBlock


@dataclass(frozen=True)
class CodeRange:
    """The closed range of the integer codes a value can take."""

    low: int
    high: int

    @property
    def signed(self) -> bool:
        return self.low < 0

    @property
    def bits(self) -> int:
        """Smallest code width, signed only when a value can be negative."""
        return max(1, code_bits(self.low, self.high))


def code_bits(low: int, high: int) -> int:
    """Smallest two's-complement width for a signed range, or binary width for a non-negative one."""
    if low >= 0:
        return high.bit_length()
    return max((-low - 1).bit_length(), max(high, 0).bit_length()) + 1


def type_range(numeric: NumericType) -> CodeRange:
    if not numeric.signed:
        return CodeRange(0, (1 << numeric.width) - 1)
    return CodeRange(-(1 << (numeric.width - 1)), (1 << (numeric.width - 1)) - 1)


def _rounded(code: int, shift: int, rounding: str | None) -> int | None:
    """`code / 2**shift` in the rounding mode, or None for a mode that is not modelled."""
    if shift <= 0:
        return code << -shift
    if rounding in (None, "TRN"):
        return code >> shift
    if rounding == "RND":
        return (code + (1 << (shift - 1))) >> shift
    if rounding == "RND_CONV":
        whole, rest = code >> shift, code & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        return whole + (rest > half or (rest == half and whole & 1))
    return None


def monotonic_cast(source: NumericType, values: CodeRange, target: NumericType) -> CodeRange | None:
    """The codes of `values` after a cast, or None when the cast could change their order.

    Rounding and saturation never swap two values. A value that wraps does.
    """
    shift = (source.width - source.integer) - (target.width - target.integer)
    low, high = (_rounded(code, shift, target.rounding) for code in (values.low, values.high))
    if low is None or high is None or target.saturation_bits:
        return None
    bounds = type_range(target)
    if target.saturation in ("SAT", "SAT_SYM"):
        smallest = -bounds.high if target.saturation == "SAT_SYM" and target.signed else bounds.low
        return CodeRange(*(min(max(code, smallest), bounds.high) for code in (low, high)))
    if target.saturation in (None, "WRAP") and bounds.low <= low and high <= bounds.high:
        return CodeRange(low, high)
    return None


def cast_range(source: NumericType, values: CodeRange, target: NumericType) -> CodeRange:
    """The codes a cast can produce; every code of the target when it may wrap."""
    return monotonic_cast(source, values, target) or type_range(target)


def _is_fixed(*types: NumericType) -> bool:
    return all(numeric.kind == "fixed" for numeric in types)


def _rectified(block: TemporalBlock) -> tuple[NumericType, CodeRange]:
    """The type and codes of a convolution after its optional ReLU; it can reach every code of its own type."""
    numeric = block.convolution.outputs[0].numeric_type
    values = type_range(numeric)
    if block.activation is None:
        return numeric, values
    rectified = block.activation.outputs[0].numeric_type
    return rectified, cast_range(numeric, CodeRange(0, max(0, values.high)), rectified)


def pooled_values(block: TemporalBlock, accumulator: NumericType) -> CodeRange | None:
    """The codes a pool compares, in its accumulator type."""
    numeric, values = _rectified(block)
    if not _is_fixed(numeric, block.convolution.outputs[0].numeric_type, accumulator, block.output.numeric_type):
        return None
    return cast_range(numeric, values, accumulator)


def block_output_range(block: TemporalBlock, pool_accumulator: NumericType | None = None) -> CodeRange:
    """The codes at the output of a convolution with its optional ReLU and maximum pool.

    `pool_accumulator` is the type in which the pool compares its values;
    without it nothing is assumed.
    """
    if block.pooling is None:
        return _rectified(block)[1]
    compared = pooled_values(block, pool_accumulator) if pool_accumulator else None
    if compared is None:
        return type_range(block.output.numeric_type)
    return cast_range(pool_accumulator, compared, block.output.numeric_type)
