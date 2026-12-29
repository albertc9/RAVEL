"""Separate resource envelopes and explicit per-core feasibility decisions."""

from dataclasses import dataclass
from math import prod, ceil

from ..analysis.dense_products import SHORT_INPUT_BITS
from .calibration import device_of


# Vitis HLS 2023.2 AvailableResources by device. BRAM units are 18 Kib.
DEVICE_CAPACITY = {"xcku5p": {"LUT": 216960, "FF": 433920, "DSP": 1824, "BRAM": 960}}
RESOURCE_NAMES = ("LUT", "FF", "DSP", "BRAM")

# Largest exact input and weight widths, added, of a routed Dense with products in logic.
MEASURED_LOGIC_PRODUCT_BITS = 6


def logic_is_measured(products) -> bool:
    return products.values.bits + products.weight_bits <= MEASURED_LOGIC_PRODUCT_BITS


def dense_luts(schedule) -> int:
    """LUT around the products of a sequential Dense matrix stage.

    The forms with exact ranges add, for every output of a step, one field per
    group of summed input values; the function that keeps short inputs in their
    multipliers also holds its result. A product in logic takes one LUT per
    partial-product bit and its share of the adder tree.
    """
    form = schedule.products_form
    if schedule.form == "packed":
        held = 3 if form.values.bits <= SHORT_INPUT_BITS else 0
        return schedule.products // form.summed_lanes * (form.field_bits + 2 + held)
    if schedule.form == "logic":
        return schedule.products * (form.values.bits * form.weight_bits + 2)
    return 32 * schedule.products


def dense_rom_blocks(schedule, weight_bits) -> int:
    """18-Kib blocks of the weights: one memory per output lane, 36 bits wide and 512 deep per block."""
    form = schedule.products_form
    word = schedule.mac_lanes * (form.weight_bits if form else weight_bits)
    return schedule.output_lanes * ceil(word / 36) * ceil(schedule.steps / 512)


def selection_luts(stage) -> int:
    """LUT that select the input values of reused position engines, one per bit and further phase."""
    engines, window = stage.arithmetic_schedule, stage.implementation
    if engines is None or window is None:
        return 0
    bits = window.kernel_rows * window.channels * stage.input.numeric.width
    return bits * engines.engines * (engines.reuse_factor - 1)


@dataclass(frozen=True)
class ResourceEstimate:
    lut: int | None = None
    ff: int | None = None
    dsp: int | None = None
    bram: int | None = None
    policy: str = "conservative-structural-envelope-v1"

    @property
    def values(self):
        return dict(zip(RESOURCE_NAMES, (self.lut, self.ff, self.dsp, self.bram)))

    def to_dict(self):
        return {"values": self.values, "status": "unknown" if self.lut is None else "predicted",
                "units": {"BRAM": "18-Kib-blocks"}, "policy": self.policy}


def estimate_resources(plan, chain) -> ResourceEstimate:
    block_stages = plan.stages[:len(chain.blocks)]
    windows = tuple(s for s in block_stages if s.implementation)
    if not windows or not plan.predicted:
        return ResourceEstimate()
    first = chain.blocks[0].convolution
    first_products = prod(next(p.shape for p in first.parameters if p.role == "weight")) * chain.blocks[0].input.shape[1]
    dense_stage = next(s for s in plan.stages[len(chain.blocks):] if s.operation_ids[0].startswith("dense_"))
    dense_lanes = dense_stage.cost.resource
    matrix = dense_stage.dense.products if dense_stage.dense else 0
    matrix_multipliers = dense_stage.dense.multipliers if dense_stage.dense else 0
    matrix_luts = dense_luts(dense_stage.dense) if dense_stage.dense else 0
    weight = next(p for p in chain.head.parameters if p.role == "weight")
    blocks = dense_rom_blocks(dense_stage.dense, weight.numeric_type.width) if dense_stage.dense else ceil(dense_lanes / 12)
    history_bits = sum(s.implementation.kernel_rows * s.implementation.width * s.implementation.channels
                       * s.input.numeric.width for s in windows)
    window_products = sum(s.implementation.products for s in windows)
    if any(stage.arithmetic for stage in plan.stages):
        lut, ff, dsp = 6000, 4000 + history_bits, 128
        for stage in block_stages:
            if stage.arithmetic:
                arithmetic = stage.arithmetic
                replicas = stage.arithmetic_schedule.engines if stage.arithmetic_schedule else chain.blocks[0].input.shape[1]
                width = arithmetic.accumulator_numeric.width
                adders = sum(arithmetic.count(name) for name in ("add_nodes", "subtract_nodes", "negate_nodes"))
                # Shared digits leave few adders that merge into one, so each bit takes a LUT.
                lut += width * adders * replicas + selection_luts(stage)
                ff += width * (adders + arithmetic.count("output_values")) * replicas
                dsp += arithmetic.count("multiply_nodes") * replicas
            else:
                products = stage.implementation.products if stage.implementation else first_products
                lut += 96 * products
                ff += 32 * products
                dsp += products
        return ResourceEstimate(lut + matrix_luts, ff + 32 * matrix, dsp + matrix_multipliers,
                                24 + blocks, "constant-matrix-structural-envelope-v2")
    # Deliberately reserve independent envelopes: no LUT/DSP interchange is used
    # to waive a limit. Native constant folding may consume considerably less.
    return ResourceEstimate(
        8000 + 80 * window_products + 96 * first_products + (matrix_luts or 32 * dense_lanes),
        4000 + 32 * window_products + history_bits + 16 * first_products,
        window_products + first_products + (matrix_multipliers if matrix else dense_lanes),
        24 + ceil(window_products / 12) + (blocks if matrix else 0),
    )


def constraint_report(part, clock, limits):
    capacity = DEVICE_CAPACITY.get(device_of(part), {})
    effective = {name: min(value, limits.get(name, value)) for name, value in capacity.items()}
    effective.update({name: value for name, value in limits.items() if name not in effective})
    return {"part": part, "clock_period_ns": clock, "resource_limits": effective,
            "limits_source": "per-core-and-device-capacity" if limits else "device-capacity" if capacity else "unknown-device-capacity",
            "explicit_limits": dict(limits), "status": "predicted-or-unknown"}


def rejection_reasons(resources, constraints):
    reasons = []
    for name, ceiling in constraints["resource_limits"].items():
        estimate = resources.values[name]
        if estimate is not None and estimate > ceiling:
            reasons.append(f"resource.{name}.exceeds_limit")
        elif estimate is None and name in constraints["explicit_limits"]:
            reasons.append(f"resource.{name}.unknown_under_explicit_limit")
    return reasons
