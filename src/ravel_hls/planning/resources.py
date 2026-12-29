"""Separate resource envelopes and explicit per-core feasibility decisions."""

from dataclasses import dataclass
from math import prod, ceil

from .calibration import device_of


# Vitis HLS 2023.2 AvailableResources by device. BRAM units are 18 Kib.
DEVICE_CAPACITY = {"xcku5p": {"LUT": 216960, "FF": 433920, "DSP": 1824, "BRAM": 960}}
RESOURCE_NAMES = ("LUT", "FF", "DSP", "BRAM")

# Largest sum of operand widths for which multipliers in logic were measured.
# There is no measurement yet, so Dense multipliers stay in DSP.
MEASURED_LOGIC_MULTIPLIER_BITS = 0


def logic_multiplier_luts(products, multipliers, input_bits, weight_bits, part) -> int:
    """LUT for `products` multipliers in logic, or 0 when `multipliers` DSP are the better choice.

    The form that takes the smaller share of the device is used. One LUT per
    partial-product bit is a structural estimate.
    """
    capacity = DEVICE_CAPACITY.get(device_of(part))
    if capacity is None or input_bits + weight_bits > MEASURED_LOGIC_MULTIPLIER_BITS:
        return 0
    luts = products * input_bits * weight_bits
    return luts if luts * capacity["DSP"] < multipliers * capacity["LUT"] else 0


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
    logic_luts = dense_stage.dense.logic_luts if dense_stage.dense else 0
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
                lut += ceil(0.7 * width * adders * replicas)
                ff += width * (adders + arithmetic.count("output_values")) * replicas
                dsp += arithmetic.count("multiply_nodes") * replicas
            else:
                products = stage.implementation.products if stage.implementation else first_products
                lut += 96 * products
                ff += 32 * products
                dsp += products
        return ResourceEstimate(lut + 32 * matrix + logic_luts, ff + 32 * matrix, dsp + matrix_multipliers,
                                24 + ceil(dense_lanes / 12), "constant-matrix-structural-envelope-v1")
    # Deliberately reserve independent envelopes: no LUT/DSP interchange is used
    # to waive a limit. Native constant folding may consume considerably less.
    return ResourceEstimate(
        8000 + 80 * window_products + 96 * first_products + 32 * dense_lanes + logic_luts,
        4000 + 32 * window_products + history_bits + 16 * first_products,
        window_products + first_products + (0 if logic_luts else dense_lanes),
        24 + ceil(window_products / 12),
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
