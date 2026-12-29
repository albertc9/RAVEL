"""Pinned analytical coverage from the vendor-measured development experiments.

Coverage is a range of hardware facts, not a model identity. Outside that range
the same formulas still count stream words, so the estimate is extrapolated and
says which facts were not measured. An estimate is a prediction at the requested
clock, never a timing/fit certificate.
"""

from dataclasses import dataclass
from math import ceil, log2

from ..domain.temporal import TemporalBlock
from .windows import InterleavedSchedule, WindowSchedule, position_choices

MEASURED_PART = "xcku5p-ffvb676-2-e"
MEASURED_CLOCK_NS = 5


@dataclass(frozen=True)
class OutsideFact:
    """One fact of the model or the target outside the range of its measurements."""

    fact: str
    value: int | float | str
    # A closed range with None for an open end, or the only measured value.
    measured: tuple[int | None, int | None] | int | str

    def to_dict(self) -> dict:
        return {"fact": self.fact, "value": self.value,
                "measured": list(self.measured) if isinstance(self.measured, tuple) else self.measured}

    def __str__(self) -> str:
        if not isinstance(self.measured, tuple):
            bounds = str(self.measured)
        else:
            low, high = self.measured
            bounds = f"{low} and more" if high is None else str(low) if low == high else f"{low} to {high}"
        return f"{self.fact} {self.value} (measured: {bounds})"


class CostProfile:
    """What the measurements behind a cost formula allow it to say."""

    def ranges(self, block, schedule, arithmetic) -> tuple:
        """The measured range of each model fact, as (name, value, low, high)."""
        raise NotImplementedError

    def measured_choice(self, block, schedule, arithmetic, reuse) -> bool:
        """Whether the planner's own choices were measured. These are never extrapolated."""
        raise NotImplementedError

    def outside(self, block, part, clock, *, schedule=None, arithmetic=None) -> tuple[OutsideFact, ...]:
        target = tuple(OutsideFact(name, value, measured) for name, value, measured in (
            ("part", part, MEASURED_PART), ("clock_period_ns", clock, MEASURED_CLOCK_NS)) if value != measured)
        return target + tuple(
            OutsideFact(name, value, (low, high)) for name, value, low, high in self.ranges(block, schedule, arithmetic)
            if value < low or (high is not None and value > high))

    def covers(self, block, part, clock, *, schedule=None, arithmetic=None, reuse=1) -> bool:
        return (self.measured_choice(block, schedule, arithmetic, reuse)
                and not self.outside(block, part, clock, schedule=schedule, arithmetic=arithmetic))

    def assess(self, block, part, clock, *, schedule=None, arithmetic=None, reuse=1) -> tuple[str, tuple[OutsideFact, ...]]:
        """The confidence of an estimate and the facts it extrapolates over."""
        if self.covers(block, part, clock, schedule=schedule, arithmetic=arithmetic, reuse=reuse):
            return "calibrated", ()
        if not part or clock is None or not self.measured_choice(block, schedule, arithmetic, reuse):
            return "uncalibrated", ()
        return "extrapolated", self.outside(block, part, clock, schedule=schedule, arithmetic=arithmetic)


@dataclass(frozen=True)
class WindowCostProfile(CostProfile):
    id: str = "ku5p-captured-window-2023.2"
    version: int = 1

    def ranges(self, block: TemporalBlock, schedule: WindowSchedule, arithmetic):
        weight = next(p for p in block.convolution.parameters if p.role == "weight")
        return (
            ("width", schedule.width, 1, 4),
            ("height", schedule.input_rows, 1, 128),
            ("channels", schedule.channels, 1, 12),
            ("filters", schedule.filters, 1, 12),
            ("kernel_rows", schedule.kernel_rows, 1, 5),
            ("stride_rows", schedule.stride_rows, 2, None),
            ("pool_rows", schedule.pool_rows, 2, 2),
            ("input_bits", block.input.numeric_type.width, 1, 10),
            ("weight_bits", weight.numeric_type.width, 1, 8),
            ("output_bits", max(t.numeric_type.width for op in block.operations for t in op.outputs), 1, 24),
        )

    def measured_choice(self, block, schedule, arithmetic, reuse):
        return schedule.positions <= 2

    def window_cycles(self, schedule: WindowSchedule) -> int:
        # Includes ordered MAC depth, local window capture, and process restart.
        return schedule.input_words + ceil(0.75 * schedule.kernel_rows * schedule.channels) + 9

    def bridge_cycles(self, bridge) -> int:
        bits = max(bridge.input.lanes, bridge.output.lanes) * bridge.input.numeric.width
        return bridge.cycles + 2 * ceil(log2(max(2, bits))) + 8

    def to_dict(self):
        return {"id": self.id, "version": self.version,
                "tool": "Vitis HLS 2023.2", "part": MEASURED_PART,
                "clock_period_ns": MEASURED_CLOCK_NS, "status": "predicted",
                "evidence": "references/qualification/aria_1_7_1_search/calibration.json"}


WINDOW_COST_PROFILE = WindowCostProfile()


@dataclass(frozen=True)
class ConstantMatrixCostProfile(CostProfile):
    """Offline-qualified counter schedules with modular shared arithmetic."""

    id: str = "ku5p-constant-matrix-counter-2023.2"
    version: int = 4
    max_input_bits: int = 12
    max_fanout: int = 17

    def ranges(self, block, schedule, arithmetic):
        # Version 3 adds measured points for kernels of one to seven rows,
        # strides of one to three rows, blocks without a pool, 11-bit inputs
        # and up to 16 filters. Version 4 adds the widest measured input, 12
        # bits, and the widest measured graph fanout, 17.
        conv = block.convolution
        return (
            ("width", conv.attribute("in_width"), 4, 4),
            ("height", conv.attribute("in_height"), 1, 256),
            ("channels", conv.attribute("n_chan"), 1, 12),
            ("filters", conv.attribute("n_filt"), 1, 16),
            ("kernel_rows", conv.attribute("filt_height"), 1, 7),
            ("stride_rows", conv.attribute("stride_height"), 1, 3),
            ("pool_rows", block.pool_rows, 1, 2),
            ("input_bits", arithmetic.input_numeric.width, 1, self.max_input_bits),
            ("accumulator_bits", arithmetic.accumulator_numeric.width, 1, 24),
            ("graph_depth", arithmetic.count("depth"), 0, 16),
            ("graph_fanout", arithmetic.count("max_fanout"), 0, self.max_fanout),
        )

    def measured_choice(self, block, schedule, arithmetic, reuse):
        return (arithmetic.sharing.dsp_product_budget == 0 and reuse in (1, 2)
                and (schedule is None or schedule.positions == max(position_choices(schedule.width))))

    def cycles(self, arithmetic, schedule, engines=None):
        """Cycles of one frame; `engines` is the arithmetic schedule, full engines without it."""
        reuse = engines.reuse_factor if engines else 1
        words = schedule.width // schedule.positions
        extra = (engines.closing_rows * words if isinstance(engines, InterleavedSchedule)
                 else schedule.convolution_rows * words * (reuse - 1))
        return schedule.input_words + extra + ceil(arithmetic.count("depth") / 4) + 3 + (reuse > 1)

    def to_dict(self):
        return {"id": self.id, "version": self.version, "status": "predicted",
                "tool": "Vitis HLS 2023.2", "part": MEASURED_PART,
                "clock_period_ns": MEASURED_CLOCK_NS,
                "evidence": "references/qualification/aria_1_8_0_separable/calibration.json"}


CONSTANT_MATRIX_COST_PROFILE = ConstantMatrixCostProfile()


def device_of(part):
    """The device of a full part name; its resources do not depend on package or speed grade."""
    return part.split("-")[0].lower() if part else None


# Signed input ports of one hardware multiplier, by device. A packed
# multiplication stays in one multiplier only when both operands fit.
MULTIPLIER_PORTS = {"xcku5p": (27, 18)}


def multiplier_ports(part):
    """Multiplier port widths of the device of `part`, or None when they are not known."""
    return MULTIPLIER_PORTS.get(device_of(part))


# Cycles a sequential Dense matrix stage needs beyond its steps: bias load,
# product and reduction pipeline, accumulation, output cast and process
# restart. Measured on KU5P at 5 ns as 9 cycles for 48 input lanes and 12 to
# 13 for 64; the estimate uses the largest. See
# references/qualification/aria_1_8_0_separable.
DENSE_MATRIX_OVERHEAD_CYCLES = 13
