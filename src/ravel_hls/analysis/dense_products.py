"""Forms of the products of a Dense step, derived from its actual weights and input range.

The outputs of a step meet the same input values, so one multiplier can form
several products of an input value:

    (w0 + w1 * 2**S + w2 * 2**2S) * x = w0 * x + w1 * x * 2**S + w2 * x * 2**2S

The products stay apart when each fits its field. A constant offset keeps the
fields non-negative, so splitting them is wiring, and the products of two
input values can be added inside the multiplier before the split.
"""

from dataclasses import dataclass, field

import numpy as np

from ..exceptions import CompatibilityError
from .ranges import CodeRange, code_bits

# Width of the adder behind a multiplier, and the products it adds. HLS binds
# every multiplier of a sum of two; from three on it leaves some in logic.
SUM_BITS = 48
SUMMED_LANES = 2
# Inputs up to this width need a function of their own to keep their multipliers.
SHORT_INPUT_BITS = 4


def dense_steps(weights: np.ndarray, mac_lanes: int, output_lanes: int) -> np.ndarray:
    """Weights as (step, output lane, input lane): input groups outside, output phases inside."""
    inputs, outputs = weights.shape
    return (weights.reshape(inputs // mac_lanes, mac_lanes, outputs // output_lanes, output_lanes)
            .transpose(0, 2, 3, 1).reshape(-1, output_lanes, mac_lanes))


@dataclass(frozen=True, eq=False)
class DenseOperands:
    """Integer codes of one Dense whose accumulator holds every product exactly."""

    weights: np.ndarray = field(repr=False)  # inputs x outputs
    values: CodeRange
    accumulator_shift: int


@dataclass(frozen=True)
class PackedProducts:
    """Several outputs share a multiplier; `summed_lanes` products are added before the split.

    A field holds `field_bits`; the fields start `spacing_bits` apart.
    """

    products_per_multiplier: int
    summed_lanes: int
    field_bits: int
    spacing_bits: int
    weight_bits: int
    values: CodeRange
    accumulator_shift: int

    def multipliers(self, mac_lanes: int, output_lanes: int) -> int:
        return mac_lanes * output_lanes // self.products_per_multiplier

    def to_dict(self) -> dict:
        return {"id": "exact-range-fields", "version": 1,
                "products_per_multiplier": self.products_per_multiplier, "summed_lanes": self.summed_lanes,
                "field_bits": self.field_bits, "spacing_bits": self.spacing_bits, "weight_bits": self.weight_bits,
                "input_codes": [self.values.low, self.values.high], "accumulator_shift": self.accumulator_shift}


@dataclass(frozen=True)
class LogicProducts:
    """Every product is formed in logic from the exact code widths."""

    weight_bits: int
    values: CodeRange
    accumulator_shift: int

    def to_dict(self) -> dict:
        return {"id": "exact-range-logic", "version": 1, "weight_bits": self.weight_bits,
                "input_codes": [self.values.low, self.values.high], "accumulator_shift": self.accumulator_shift}


def field_codes(steps: np.ndarray, products_per_multiplier: int) -> np.ndarray:
    """Weights with the borrow of the field below, so that the packed operand is a concatenation."""
    codes = steps.copy()
    for lane in range(codes.shape[1]):
        if lane % products_per_multiplier:
            codes[:, lane] -= codes[:, lane - 1] < 0
    return codes


def field_sums(steps: np.ndarray, summed_lanes: int, values: CodeRange) -> CodeRange:
    """Range of a field over every step, output and group of added products."""
    products = np.stack((steps * values.low, steps * values.high))
    grouped = lambda extreme: extreme.reshape(*steps.shape[:2], -1, summed_lanes).sum(-1)
    return CodeRange(min(0, int(grouped(products.min(0)).min())), max(0, int(grouped(products.max(0)).max())))


def _signed_bits(codes: np.ndarray) -> int:
    return max(code_bits(min(-1, int(codes.min())), int(codes.max())), 1)


def synthesis_binds(values: CodeRange, weight_bits: int, summed_lanes: int) -> bool:
    """Whether HLS builds the multipliers of a packing, as measured for 2 to 11 input bits.

    It moves a multiplier with a short input to logic against its binding,
    unless the input is unsigned, the product is part of a sum of two, and the
    operands are not both tiny.
    """
    if values.bits > SHORT_INPUT_BITS:
        return True
    return (not values.signed and summed_lanes == SUMMED_LANES
            and values.bits >= 2 and values.bits + weight_bits >= 6)


def pack_products(operands: DenseOperands, mac_lanes: int, output_lanes: int, ports: tuple[int, int]) -> PackedProducts | None:
    """The packing with the fewest multipliers that fits the ports and that synthesis binds, or None."""
    wide, narrow = max(ports), min(ports)
    if operands.values.bits + (not operands.values.signed) > narrow:
        return None
    steps = dense_steps(operands.weights, mac_lanes, output_lanes)
    for packed in (count for count in range(output_lanes, 0, -1) if output_lanes % count == 0):
        weight_bits = _signed_bits(field_codes(steps, packed))
        for lanes in (count for count in (SUMMED_LANES, 1) if mac_lanes % count == 0):
            sums = field_sums(steps, lanes, operands.values)
            field_bits = max(weight_bits, (sums.high - sums.low).bit_length())
            # Fields as far apart as the port allows, which keeps the operand long.
            spacing = min((wide - weight_bits) // (packed - 1), (SUM_BITS - 1) // packed) if packed > 1 else field_bits
            if (weight_bits <= wide and field_bits <= spacing and packed * spacing < SUM_BITS
                    and synthesis_binds(operands.values, weight_bits, lanes)):
                return PackedProducts(packed, lanes, field_bits, spacing, weight_bits, operands.values,
                                      operands.accumulator_shift)
    return None


def logic_products(operands: DenseOperands) -> LogicProducts:
    return LogicProducts(_signed_bits(operands.weights), operands.values, operands.accumulator_shift)


@dataclass(frozen=True, eq=False)
class ProductConstants:
    """What the weights of one matrix contribute to its recorded form."""

    codes: np.ndarray  # as (step, output lane, input lane)
    offset: int = 0
    removed: int = 0


def product_constants(weights: np.ndarray, schedule: dict) -> ProductConstants:
    """Lower weight codes to a recorded form, or refuse weights that leave its ranges."""
    form = schedule.get("logic") or schedule["packing"]
    values = CodeRange(*form["input_codes"])
    steps = dense_steps(weights, schedule["mac_lanes"], schedule["output_lanes"])
    packed = "field_bits" in form
    codes = field_codes(steps, form["products_per_multiplier"]) if packed else steps
    sums = field_sums(steps, form["summed_lanes"], values) if packed else None
    if _signed_bits(codes) > form["weight_bits"] or (packed and (sums.high - sums.low).bit_length() > form["field_bits"]):
        raise CompatibilityError("The Dense weights leave the ranges its multipliers were built for; use ordinary conversion")
    if not packed:
        return ProductConstants(codes)
    # Each accumulator adds one offset for every group of input values.
    return ProductConstants(codes, -sums.low, -sums.low * (schedule["inputs"] // form["summed_lanes"]))


def weight_codes(parameter, inputs: int, outputs: int) -> np.ndarray:
    """Integer codes of a Dense weight parameter as inputs x outputs."""
    precision = parameter.numeric_type
    values = np.asarray(parameter.values) * 2.0 ** (precision["width"] - precision["integer"])
    return np.rint(values).astype(np.int64).reshape(inputs, outputs)
