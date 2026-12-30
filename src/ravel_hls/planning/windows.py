"""Geometry-derived schedules for independent-position temporal arithmetic."""

from dataclasses import asdict, dataclass

from ..analysis.dense_products import LogicProducts, PackedProducts
from ..analysis.ranges import monotonic_cast, pooled_values
from ..domain.graph import NumericType
from ..domain.temporal import TemporalBlock


@dataclass(frozen=True)
class WindowSchedule:
    input_rows: int
    width: int
    channels: int
    filters: int
    kernel_rows: int
    stride_rows: int
    convolution_rows: int
    pool_rows: int
    output_rows: int
    positions: int

    @property
    def input_words(self) -> int:
        return self.input_rows * self.width // self.positions

    @property
    def products(self) -> int:
        return self.positions * self.kernel_rows * self.channels * self.filters

    def to_dict(self) -> dict:
        return {
            "id": "captured-window-positions",
            "version": 1,
            **asdict(self),
            "input_words": self.input_words,
            "arithmetic_order": "kernel-channel-filter",
            "storage": "partitioned-row-history-and-local-window",
            "target_loop_ii": 1,
            "drains_complete_frame": True,
        }


@dataclass(frozen=True)
class FinishedValues:
    """Operations whose result a convolution writes itself, in the order they apply."""

    operations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"id": "finished-convolution-values", "version": 1, "operations": list(self.operations)}


def finished_values(block: TemporalBlock, native) -> FinishedValues | None:
    """What a convolution can finish before its stream.

    A ReLU acts on each value. A maximum pool compares values in its
    accumulator type and casts the largest; when that cast keeps the order of
    every value that can arrive, it can come first.
    """
    if block.activation is None or not native:
        return None
    if block.pooling is None:
        return FinishedValues((block.activation.id,))
    accumulator = native[block.pooling.id].get("accumulator_numeric")
    if accumulator is not None:
        accumulator = NumericType(**accumulator)
        compared = pooled_values(block, accumulator)
        if compared and monotonic_cast(accumulator, compared, block.output.numeric_type):
            return FinishedValues((block.activation.id, block.pooling.id))
    return FinishedValues((block.activation.id,))


def position_choices(width: int) -> tuple[int, ...]:
    """Numbers of width positions one stream word can carry."""
    return tuple(positions for positions in range(1, min(width, 4) + 1) if width % positions == 0)


def window_schedules(block: TemporalBlock) -> tuple[WindowSchedule, ...]:
    """Only admit the geometry implemented by the registered window lowering."""
    conv = block.convolution.attribute
    windows = tuple(operation for operation in (block.convolution, block.pooling) if operation is not None)
    if any(operation.attribute(name, 0) for operation in windows
           for name in ("pad_top", "pad_bottom", "pad_left", "pad_right")):
        return ()
    if conv("filt_width") != 1 or conv("stride_width") != 1:
        return ()
    if block.pooling is not None:
        pool = block.pooling.attribute
        if (pool("pool_width") != 1 or pool("stride_width") != 1
                or pool("stride_height") != pool("pool_height")):
            return ()
    width = conv("in_width")
    return tuple(
        WindowSchedule(conv("in_height"), width, conv("n_chan"), conv("n_filt"),
                       conv("filt_height"), conv("stride_height"), conv("out_height"),
                       block.pool_rows, block.output_rows, positions)
        for positions in position_choices(width)
    )


@dataclass(frozen=True)
class DenseSchedule:
    """Sequential Dense with several outputs: one input group and some outputs per step."""

    inputs: int
    outputs: int
    mac_lanes: int
    output_lanes: int
    # Field width when two outputs of a step share one multiplier per input
    # value and nothing is known beyond the types.
    shared_field: int = 0
    # The form of the products when their exact ranges are known.
    products_form: PackedProducts | LogicProducts | None = None

    @property
    def steps(self) -> int:
        return self.inputs // self.mac_lanes * (self.outputs // self.output_lanes)

    @property
    def products(self) -> int:
        return self.mac_lanes * self.output_lanes

    @property
    def form(self) -> str:
        return ("logic" if isinstance(self.products_form, LogicProducts) else
                "packed" if self.products_form else "shared" if self.shared_field else "plain")

    @property
    def multipliers(self) -> int:
        """Hardware multipliers of the device, not products."""
        if self.form == "logic":
            return 0
        if self.form == "packed":
            return self.products_form.multipliers(self.mac_lanes, self.output_lanes)
        return self.products // 2 if self.shared_field else self.products

    def to_dict(self) -> dict:
        recorded = {"packed": "packing", "logic": "logic"}.get(self.form)
        return {"id": "matrix-sequential", "version": 1, "inputs": self.inputs, "outputs": self.outputs,
                "mac_lanes": self.mac_lanes, "output_lanes": self.output_lanes,
                "steps": self.steps, "products": self.products, "multipliers": self.multipliers,
                **({"packing": {"id": "shared-input-multiplier", "version": 1, "products_per_multiplier": 2,
                                "field_bits": self.shared_field}} if self.form == "shared" else {}),
                **({recorded: self.products_form.to_dict()} if recorded else {}),
                "accumulation": "ordered", "target_loop_ii": 1}


def dense_schedules(inputs: int, outputs: int, mac_lanes: int, shared_field: int | None = None) -> tuple[DenseSchedule, ...]:
    """Every way to share the outputs evenly across steps.

    The outputs of a step meet the same input values. When `shared_field` is
    given and they come in pairs, each pair uses one multiplier per input value.
    """
    if inputs % mac_lanes:
        return ()
    return tuple(DenseSchedule(inputs, outputs, mac_lanes, lanes, shared_field if shared_field and lanes % 2 == 0 else 0)
                 for lanes in range(1, outputs + 1) if outputs % lanes == 0)


@dataclass(frozen=True)
class ArithmeticSchedule:
    """Share position engines across finite phases of an accepted stream word."""

    position_lanes: int
    engines: int

    @property
    def reuse_factor(self):
        return self.position_lanes // self.engines

    def to_dict(self):
        return {"id": "phased-position-engines", "version": 2,
                "position_lanes": self.position_lanes, "engines": self.engines,
                "reuse_factor": self.reuse_factor, "phase_loop_ii": 1,
                "extra_phases": "complete-convolution-windows-only"}


@dataclass(frozen=True)
class InterleavedSchedule:
    """Finish each window during the rows a strided convolution only reads.

    The first phase of a window reads the row that completes it; each later
    phase reads the kept history one row later.
    """

    position_lanes: int
    engines: int
    # Rows without input after the last one, for the phases the input leaves no row for.
    closing_rows: int

    @property
    def reuse_factor(self):
        return self.position_lanes // self.engines

    def to_dict(self):
        return {"id": "interleaved-position-engines", "version": 1,
                "position_lanes": self.position_lanes, "engines": self.engines,
                "reuse_factor": self.reuse_factor, "phase_loop_ii": 1, "closing_rows": self.closing_rows}


def arithmetic_schedules(window: WindowSchedule):
    """Full engines, engines reused in extra cycles, and engines reused in the idle rows of a stride."""
    positions = window.positions
    divisors = [engines for engines in range(positions, 0, -1) if positions % engines == 0]
    following = window.input_rows - ((window.convolution_rows - 1) * window.stride_rows + window.kernel_rows)
    return (*(ArithmeticSchedule(positions, engines) for engines in divisors),
            *(InterleavedSchedule(positions, engines, max(0, positions // engines - 1 - following))
              for engines in divisors if 1 < positions // engines <= window.stride_rows))
