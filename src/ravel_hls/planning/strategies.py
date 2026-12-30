"""Closed, pure strategy capabilities over immutable semantic stage facts."""

from dataclasses import dataclass, field, replace
from itertools import product
from math import prod
from typing import Callable
from .arithmetic import ConstantArithmetic

from ..domain.temporal import Finding, LayoutView, TemporalBlock
from ..domain.graph import OperationFacts
from .chain import Candidate, Cost, StreamContract
from .schedules import TokenSchedule, temporal_schedule
from .windows import FinishedValues, arithmetic_schedules, dense_schedules, window_schedules
from .calibration import WINDOW_COST_PROFILE, CONSTANT_MATRIX_COST_PROFILE, DENSE_MATRIX_OVERHEAD_CYCLES, multiplier_ports
from ..analysis.multipliers import shared_operand_field, signed_width
from .resources import logic_is_measured
from ..analysis.dense_products import SHORT_INPUT_BITS, DenseOperands, logic_products, pack_products


@dataclass(frozen=True)
class StageContext:
    external_endpoint: str
    input_strategy: str
    temporal_packing: int
    dense_parallelism: int
    input_cycles: int
    dense_cycles: int
    part: str | None = None
    clock_period: float | None = None
    arithmetic: tuple[tuple[str, tuple[ConstantArithmetic, ...]], ...] = ()
    dense_operands: DenseOperands | None = None
    finishes: tuple[tuple[str, FinishedValues | None], ...] = ()

    def arithmetic_for(self, operation_id):
        return next((choices for name, choices in self.arithmetic if name == operation_id), ())

    def finish_for(self, operation_id):
        return next((finish for name, finish in self.finishes if name == operation_id), None)


@dataclass(frozen=True)
class StageRequest:
    semantic: TemporalBlock | LayoutView | OperationFacts | tuple[OperationFacts, ...]
    context: StageContext
    previous: StreamContract | None = None
    layout: LayoutView | None = None


@dataclass(frozen=True)
class Capability:
    candidates: tuple[Candidate, ...] = ()
    findings: tuple[Finding, ...] = ()

    @property
    def applicable(self) -> bool:
        return bool(self.candidates)


@dataclass(frozen=True)
class StageStrategy:
    id: str
    version: int
    evaluator: Callable[[StageRequest, str, int], Capability] = field(compare=False, repr=False)

    def evaluate(self, request: StageRequest) -> Capability:
        return self.evaluator(request, self.id, self.version)

    def to_dict(self) -> dict:
        return {"id": self.id, "version": self.version}


def _temporal(request, strategy, version):
    block, context = request.semantic, request.context
    if not isinstance(block, TemporalBlock):
        return Capability()
    external = block.input.id == context.external_endpoint
    specialized = strategy != "hls4ml-temporal-block"
    if external != specialized or (specialized and strategy != context.input_strategy):
        return Capability()
    if specialized and (block.activation is None or block.pooling is None):
        return Capability()
    convolution, pooled = block.convolution, block.output
    input_lanes = int(convolution.attribute("n_chan"))
    output_lanes = int(convolution.attribute("n_filt"))
    if specialized:
        input_lanes *= block.input.shape[1] * context.temporal_packing
        output_lanes *= pooled.shape[1]
    source = StreamContract(block.input.id, block.input.shape, block.input.numeric_type, input_lanes)
    target = StreamContract(pooled.id, pooled.shape, pooled.numeric_type, output_lanes)
    weight = next((parameter for parameter in convolution.parameters if parameter.role == "weight"), None)
    multipliers = prod(weight.shape) if weight is not None else 0
    for operation in (block.convolution, block.pooling):
        if operation is not None and any(operation.attribute(name, 0) != 0 for name in ("pad_top", "pad_bottom", "pad_left", "pad_right")):
            return Capability(findings=(Finding("strategy.geometry.padding", "The qualified temporal schedule requires valid unpadded windows", operation.id),))
    try:
        schedule = temporal_schedule(block, input_lanes, output_lanes)
    except ValueError as error:
        return Capability(findings=(Finding("strategy.schedule.event_bound", str(error), convolution.id),))
    lower_bound = max(source.words, target.words)
    base = Candidate(strategy, version, tuple(operation.id for operation in block.operations), source, target,
                                Cost(context.input_cycles if specialized else lower_bound, multipliers, lower_bound), specialized,
                                "analytical" if specialized else "uncalibrated-native", schedule)
    variants = []
    for arithmetic in context.arithmetic_for(convolution.id) if strategy == "phara" else ():
        confidence, outside = CONSTANT_MATRIX_COST_PROFILE.assess(block, context.part, context.clock_period, arithmetic=arithmetic)
        variants.append(replace(base, arithmetic=arithmetic, confidence=confidence, outside=outside,
                                cost=Cost(context.input_cycles + 5, multipliers, context.input_cycles + 5)))
    return Capability((base, *variants))


def _layout(request, strategy, version):
    if not isinstance(request.semantic, LayoutView) or request.previous is None:
        return Capability()
    view, source = request.semantic, request.previous
    if source.tensor_id != view.input.id or not view.input.numeric_type.preserves_codes_in(view.output.numeric_type):
        return Capability(findings=(Finding("strategy.layout.codes", "Layout view does not preserve the endpoint's integer codes", view.operation.id),))
    output = StreamContract(view.output.id, view.output.shape, view.output.numeric_type, source.lanes)
    return Capability((Candidate(strategy, version, (view.operation.id,), source, output, Cost(0, 0, 0), False,
                                schedule=TokenSchedule(source.words, output.words, tuple(range(1, output.words + 1)))),))


def _scheduled(request, strategy, version):
    block = request.semantic
    if not isinstance(block, TemporalBlock) or block.input.id == request.context.external_endpoint:
        return Capability()
    candidates = []
    findings = []
    for implementation in window_schedules(block):
        confidence, outside = WINDOW_COST_PROFILE.assess(
            block, request.context.part, request.context.clock_period, schedule=implementation)
        pooled = block.output
        source = StreamContract(block.input.id, block.input.shape, block.input.numeric_type,
                                implementation.positions * implementation.channels)
        target = StreamContract(pooled.id, pooled.shape, pooled.numeric_type,
                                implementation.positions * implementation.filters)
        try:
            schedule = temporal_schedule(block, source.lanes, target.lanes)
        except ValueError as error:
            findings.append(Finding("strategy.schedule.event_bound", str(error), block.convolution.id))
            continue
        candidates.append(Candidate(
            strategy, version,
            tuple(operation.id for operation in block.operations), source, target,
            Cost(implementation.input_words if confidence == "uncalibrated" else WINDOW_COST_PROFILE.window_cycles(implementation),
                 implementation.products, implementation.input_words),
            True, confidence, schedule, implementation, outside=outside,
            finish=request.context.finish_for(block.convolution.id),
        ))
    return Capability(tuple(candidates), tuple(findings))


def _dense(request, strategy, version):
    head, layout, context = request.semantic, request.layout, request.context
    if not isinstance(head, OperationFacts) or head.kind != "dense" or layout is None or head.attribute("n_out") != 1:
        return Capability()
    lanes = layout.input.shape[-1] * layout.input.shape[-2]
    source = StreamContract(layout.output.id, layout.output.shape, layout.output.numeric_type, lanes)
    output = head.outputs[0]
    target = StreamContract(output.id, output.shape, output.numeric_type, 1)
    return Capability((Candidate(strategy, version, (head.id,), source, target,
                                Cost(context.dense_cycles, layout.input.shape[-1] * context.dense_parallelism, context.dense_cycles), True,
                                schedule=TokenSchedule(source.words, target.words, (source.words,) * target.words)),))


MAX_ROM_WORD_BITS = 1024  # default width limit of the vendor arbitrary-precision integer


def dense_forms(schedule, operands, ports):
    """The ways to form the products of one schedule.

    With the exact operand ranges, several outputs of a step share a
    multiplier, or narrow products are formed in logic. The ranking of the
    search weighs the two. Without the ranges or the ports of the device the
    schedule keeps the form that follows from the types alone.
    """
    if operands is None or ports is None:
        return (schedule,)
    packed = pack_products(operands, schedule.mac_lanes, schedule.output_lanes, ports)
    logic = logic_products(operands)
    # Synthesis builds short products in logic whatever form asks for a multiplier.
    unbound = packed is None and operands.values.bits <= SHORT_INPUT_BITS
    forms = (packed,) * (packed is not None) + (logic,) * (unbound or logic_is_measured(logic))
    return tuple(replace(schedule, shared_field=0, products_form=form) for form in forms) or (schedule,)


def _dense_matrix(request, strategy, version):
    """A Dense with several outputs: sequential over input groups, some outputs per step."""
    head, layout, context = request.semantic, request.layout, request.context
    if not isinstance(head, OperationFacts) or head.kind != "dense" or layout is None or head.attribute("n_out") == 1:
        return Capability()
    lanes = layout.input.shape[-1] * layout.input.shape[-2]
    weight = next(parameter for parameter in head.parameters if parameter.role == "weight")
    # Use the requested parallelism, or the largest smaller one whose input
    # group still fits one ROM word.
    groups = [layout.input.shape[-1] * factor for factor in range(context.dense_parallelism, 0, -1)
              if context.dense_parallelism % factor == 0]
    mac_lanes = next((group for group in groups if lanes % group == 0
                      and group * weight.numeric_type.width <= MAX_ROM_WORD_BITS), 0)
    ports = multiplier_ports(context.part)
    widths = signed_width(layout.output.numeric_type), signed_width(weight.numeric_type)
    shared = shared_operand_field(*widths, ports) if ports else None
    schedules = tuple(
        form for schedule in (dense_schedules(head.attribute("n_in"), head.attribute("n_out"), mac_lanes, shared)
                              if mac_lanes else ())
        for form in dense_forms(schedule, context.dense_operands, ports))
    if not schedules:
        return Capability(findings=(Finding("strategy.geometry.dense_stream",
                                            "Dense input groups must divide the stream word and the Dense input", head.id),))
    source = StreamContract(layout.output.id, layout.output.shape, layout.output.numeric_type, lanes)
    output = head.outputs[0]
    target = StreamContract(output.id, output.shape, output.numeric_type, head.attribute("n_out"))
    return Capability(tuple(Candidate(
        strategy, version, (head.id,), source, target,
        Cost(schedule.steps + DENSE_MATRIX_OVERHEAD_CYCLES, schedule.multipliers or schedule.products, schedule.steps + DENSE_MATRIX_OVERHEAD_CYCLES), True,
        schedule=TokenSchedule(source.words, target.words, (source.words,) * target.words), dense=schedule)
        for schedule in schedules))


def _head_tail(request, strategy, version):
    """The ReLU and Dense layers after a hidden Dense stay native: one word in, one word out."""
    tail = request.semantic
    if not isinstance(tail, tuple) or not tail or request.previous is None:
        return Capability()
    output = tail[-1].outputs[0]
    target = StreamContract(output.id, output.shape, output.numeric_type, prod(output.shape))
    return Capability((Candidate(strategy, version, tuple(operation.id for operation in tail), request.previous, target,
                                Cost(1, 0, len(tail)), False,
                                schedule=TokenSchedule(request.previous.words, target.words, (request.previous.words,) * target.words)),))


def _affine(request, strategy, version):
    capability = _scheduled(request, strategy, version)
    if not capability.candidates:
        return capability
    candidates = []
    choices = request.context.arithmetic_for(request.semantic.convolution.id)
    for candidate, arithmetic in product(capability.candidates, choices):
        for schedule in arithmetic_schedules(candidate.implementation):
            confidence, outside = CONSTANT_MATRIX_COST_PROFILE.assess(
                request.semantic, request.context.part, request.context.clock_period,
                schedule=candidate.implementation, arithmetic=arithmetic, reuse=schedule.reuse_factor)
            candidates.append(replace(
                candidate, arithmetic=arithmetic, arithmetic_schedule=schedule, confidence=confidence, outside=outside,
                cost=Cost(CONSTANT_MATRIX_COST_PROFILE.cycles(arithmetic, candidate.implementation, schedule),
                          candidate.cost.resource, candidate.cost.latency)))
    return Capability(tuple(candidates), capability.findings)


TEMPORAL_STRATEGIES = (
    StageStrategy("aria-wide-stream", 2, _temporal),
    StageStrategy("phara", 1, _temporal),
    StageStrategy("hls4ml-temporal-block", 1, _temporal),
    StageStrategy("aria-window-stream", 1, _scheduled),
    StageStrategy("aria-affine-window", 1, _affine),
    StageStrategy("identity-layout-view", 1, _layout),
    StageStrategy("aria-dense-wide", 1, _dense),
    StageStrategy("aria-dense-matrix", 1, _dense_matrix),
    StageStrategy("hls4ml-head-tail", 1, _head_tail),
)
