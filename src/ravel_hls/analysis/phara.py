"""Exact modular arithmetic used by PHARA analysis."""

from dataclasses import dataclass
import hashlib
import json
from types import MappingProxyType
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..domain import ParameterPayload
from ..exceptions import CompatibilityError
from .digit_sharing import share_digits


# How a constant matrix graph shares arithmetic. Version 1 shares whole products
# and pairs of them; a project recorded with it is refreshed with it. Version 2
# shares pairs of signed digits.
WHOLE_PRODUCT_SHARING = 1
DIGIT_SHARING = 2


@dataclass(frozen=True)
class SharingPolicy:
    """The recorded choices that rebuild a constant matrix graph from new coefficients."""

    version: int
    dsp_product_budget: int

    @classmethod
    def recorded(cls, realization: Mapping[str, Any]) -> "SharingPolicy":
        budget = realization.get("dsp_product_budget", realization["graph_summary"].get("dsp_product_budget", 0))
        return cls(realization["policy"]["version"], budget)


# With shared digits, 16 multiplied products save about one percent of the adder
# bits, so new graphs use no DSP.
CURRENT_SHARING = SharingPolicy(DIGIT_SHARING, 0)


@dataclass(frozen=True)
class AffineNode:
    """One immutable operation in a PHARA affine graph."""

    id: str
    operation: str
    inputs: tuple[str, ...]
    value: int | None = None


@dataclass(frozen=True)
class AffineGraph:
    """An affine integer-code graph evaluated modulo ``modulus``."""

    input_ids: tuple[str, ...]
    nodes: tuple[AffineNode, ...]
    output_ids: tuple[str, ...]
    modulus: int


@dataclass(frozen=True)
class AffineProof:
    """Result of comparing a graph with reference coefficient vectors."""

    status: str
    modulus: int
    reference_coefficients: tuple[tuple[int, ...], ...]
    realized_coefficients: tuple[tuple[int, ...], ...]
    graph_sha256: str
    identity: str


@dataclass(frozen=True)
class DirectSupertileAnalysis:
    """Direct constant-multiply realization of one pool-aligned supertile."""

    graph: AffineGraph
    proof: AffineProof
    summary: Mapping[str, int]


@dataclass(frozen=True)
class DaSupertileAnalysis:
    """Multiplierless realization of one pool-aligned supertile."""

    graph: AffineGraph
    proof: AffineProof
    summary: Mapping[str, int]


@dataclass(frozen=True)
class HybridSupertileAnalysis:
    """CSD/CSE realization with selected products assigned to DSPs."""

    graph: AffineGraph
    proof: AffineProof
    summary: Mapping[str, int]


@dataclass(frozen=True)
class PoolAlignedSchedule:
    """Static production schedule for one pool-aligned temporal packing."""

    input_words: int
    output_words: int
    cycles: int
    output_after_input_words: tuple[int, ...]
    buffer_rows: int


@dataclass(frozen=True)
class RowCreditSchedule:
    """One-output-per-cycle schedule with input reads derived from row credits."""

    input_words: int
    output_words: int
    cycles: int
    read_on_output: tuple[bool, ...]
    max_live_rows: int
    buffer_rows: int


def build_pool_aligned_schedule(
    *,
    input_rows: int,
    temporal_pack: int,
    kernel_rows: int,
    convolution_stride: int,
    pool_rows: int,
) -> PoolAlignedSchedule:
    """Derive the q1 production points for a valid convolution and pool."""

    input_words = input_rows // temporal_pack
    convolution_rows = (input_rows - kernel_rows) // convolution_stride + 1
    output_words = convolution_rows // pool_rows
    production = tuple(
        (
            pool_index * pool_rows * convolution_stride
            + (pool_rows - 1) * convolution_stride
            + kernel_rows
            - 1
        )
        // temporal_pack
        for pool_index in range(output_words)
    )
    return PoolAlignedSchedule(
        input_words=input_words,
        output_words=output_words,
        cycles=input_words,
        output_after_input_words=production,
        buffer_rows=kernel_rows + convolution_stride + temporal_pack,
    )


def build_row_credit_schedule(
    *,
    input_rows: int,
    temporal_pack: int,
    kernel_rows: int,
    convolution_stride: int,
    pool_rows: int,
) -> RowCreditSchedule:
    """Derive reads that keep q1 output continuous with a bounded row buffer."""

    input_words = input_rows // temporal_pack
    convolution_rows = (input_rows - kernel_rows) // convolution_stride + 1
    output_words = convolution_rows // pool_rows
    previous_required_words = 0
    reads = []
    live_rows = []
    for pool_index in range(output_words):
        first_row = pool_index * pool_rows * convolution_stride
        required_last_row = (
            first_row
            + (pool_rows - 1) * convolution_stride
            + kernel_rows
            - 1
        )
        required_words = required_last_row // temporal_pack + 1
        reads.append(required_words > previous_required_words)
        previous_required_words = required_words
        live_rows.append(required_words * temporal_pack - first_row)
    supertile_rows = kernel_rows + (pool_rows - 1) * convolution_stride
    return RowCreditSchedule(
        input_words=input_words,
        output_words=output_words,
        cycles=output_words,
        read_on_output=tuple(reads),
        max_live_rows=max(live_rows),
        buffer_rows=supertile_rows + temporal_pack,
    )


@dataclass(frozen=True)
class FillCycleSchedule:
    """Row-credit schedule for any kernel and stride: one read and one output per cycle at most."""

    input_words: int
    output_words: int
    cycles: int
    fill_cycles: int
    drain_cycles: int
    max_live_rows: int
    buffer_rows: int


# The canonical row-credit lowering reads at most once per pooled output and is
# qualified for this geometry only. Other geometries use the fill-cycle schedule.
CANONICAL_ROW_CREDIT = (("kernel_rows", 5), ("convolution_stride", 3))


def canonical_row_credit(*, kernel_rows: int, convolution_stride: int) -> bool:
    return (("kernel_rows", kernel_rows), ("convolution_stride", convolution_stride)) == CANONICAL_ROW_CREDIT


def build_fill_cycle_schedule(
    *,
    input_rows: int,
    temporal_pack: int,
    kernel_rows: int,
    convolution_stride: int,
    pool_rows: int,
) -> FillCycleSchedule:
    """Derive the cycles that keep every supertile complete before it is computed.

    A cycle reads one input word while the next supertile is incomplete, or
    while unread words remain after the last output. It produces when the
    supertile is complete. The row buffer holds whole input words.
    """

    input_words = input_rows // temporal_pack
    convolution_rows = (input_rows - kernel_rows) // convolution_stride + 1
    output_words = convolution_rows // pool_rows
    advance = pool_rows * convolution_stride
    span = kernel_rows + (pool_rows - 1) * convolution_stride
    words_read = produced = cycles = fill_cycles = drain_cycles = max_live_rows = 0
    while produced < output_words or words_read < input_words:
        producing = produced < output_words
        required_words = (produced * advance + span - 1) // temporal_pack + 1 if producing else input_words
        if words_read < input_words and words_read < required_words:
            words_read += 1
        if producing and words_read >= required_words:
            max_live_rows = max(max_live_rows, words_read * temporal_pack - produced * advance)
            produced += 1
        elif producing:
            fill_cycles += 1
        else:
            drain_cycles += 1
        cycles += 1
    buffer_rows = -(-max(max_live_rows, temporal_pack) // temporal_pack) * temporal_pack
    return FillCycleSchedule(input_words, output_words, cycles, fill_cycles, drain_cycles,
                             max_live_rows, buffer_rows)


def evaluate(graph: AffineGraph, input_codes: tuple[int, ...]) -> tuple[int, ...]:
    """Evaluate one PHARA graph over integer codes with explicit wrapping."""

    values = {
        input_id: value % graph.modulus
        for input_id, value in zip(graph.input_ids, input_codes)
    }
    for node in graph.nodes:
        operands = tuple(values[input_id] for input_id in node.inputs)
        if node.operation == "constant" and node.value is not None:
            value = node.value
        elif node.operation == "multiply" and node.value is not None:
            value = operands[0] * node.value
        elif node.operation == "shift" and node.value is not None:
            value = operands[0] << node.value
        elif node.operation == "add":
            value = operands[0] + operands[1]
        elif node.operation == "subtract":
            value = operands[0] - operands[1]
        elif node.operation == "negate":
            value = -operands[0]
        else:
            raise ValueError(f"Unsupported PHARA affine operation: {node.operation}")
        values[node.id] = value % graph.modulus
    return tuple(values[output_id] for output_id in graph.output_ids)


def prove_equivalent(
    graph: AffineGraph,
    reference_coefficients: tuple[tuple[int, ...], ...],
) -> AffineProof:
    """Prove output coefficient vectors equal the reference modulo the graph width."""

    has_affine_constant = any(
        node.operation == "constant" for node in graph.nodes
    ) or any(len(vector) == len(graph.input_ids) + 1 for vector in reference_coefficients)
    width = len(graph.input_ids) + int(has_affine_constant)
    vectors: dict[str, tuple[int, ...]] = {
        input_id: tuple(
            1 if index == input_index else 0 for index in range(width)
        )
        for input_index, input_id in enumerate(graph.input_ids)
    }
    for node in graph.nodes:
        operands = tuple(vectors[input_id] for input_id in node.inputs)
        if node.operation == "constant" and node.value is not None:
            vector = tuple(
                node.value if index == width - 1 else 0 for index in range(width)
            )
        elif node.operation == "multiply" and node.value is not None:
            vector = tuple(coefficient * node.value for coefficient in operands[0])
        elif node.operation == "shift" and node.value is not None:
            vector = tuple(coefficient << node.value for coefficient in operands[0])
        elif node.operation == "add":
            vector = tuple(left + right for left, right in zip(*operands))
        elif node.operation == "subtract":
            vector = tuple(left - right for left, right in zip(*operands))
        elif node.operation == "negate":
            vector = tuple(-coefficient for coefficient in operands[0])
        else:
            raise ValueError(f"Unsupported PHARA affine operation: {node.operation}")
        vectors[node.id] = tuple(value % graph.modulus for value in vector)

    realized = tuple(vectors[output_id] for output_id in graph.output_ids)
    reference = tuple(
        tuple(value % graph.modulus for value in coefficients)
        for coefficients in reference_coefficients
    )
    status = "proven" if realized == reference else "rejected"
    graph_sha256 = _canonical_sha256(
        {
            "input_ids": list(graph.input_ids),
            "modulus": graph.modulus,
            "nodes": [
                {
                    "id": node.id,
                    "inputs": list(node.inputs),
                    "operation": node.operation,
                    "value": node.value,
                }
                for node in graph.nodes
            ],
            "output_ids": list(graph.output_ids),
        }
    )
    proof_statement = {
        "graph_sha256": graph_sha256,
        "modulus": graph.modulus,
        "realized_coefficients": [list(vector) for vector in realized],
        "reference_coefficients": [list(vector) for vector in reference],
        "status": status,
    }
    return AffineProof(
        status=status,
        modulus=graph.modulus,
        reference_coefficients=reference,
        realized_coefficients=realized,
        graph_sha256=graph_sha256,
        identity=_canonical_sha256(proof_statement),
    )


def analyze_direct_supertile(
    *,
    weight_codes: tuple[tuple[int, ...], ...],
    aligned_bias_codes: tuple[int, ...],
    convolution_stride: int,
    modulus: int,
) -> DirectSupertileAnalysis:
    """Build and prove the direct graph for two convolution rows pooled together."""

    kernel_rows = len(weight_codes)
    filter_lanes = len(aligned_bias_codes)
    convolution_rows = 2
    input_rows = kernel_rows + convolution_stride
    input_ids = tuple(f"x{row}" for row in range(input_rows))
    nodes: list[AffineNode] = []
    output_ids = []
    reference = []
    for convolution_row in range(convolution_rows):
        input_offset = convolution_row * convolution_stride
        for filter_lane in range(filter_lanes):
            prefix = f"y{convolution_row}_f{filter_lane}"
            accumulator = f"{prefix}_bias"
            nodes.append(
                AffineNode(
                    id=accumulator,
                    operation="constant",
                    inputs=(),
                    value=aligned_bias_codes[filter_lane],
                )
            )
            coefficients = [0] * input_rows
            for kernel_row in range(kernel_rows):
                coefficient = weight_codes[kernel_row][filter_lane]
                input_row = input_offset + kernel_row
                product = f"{prefix}_product{kernel_row}"
                nodes.append(
                    AffineNode(
                        id=product,
                        operation="multiply",
                        inputs=(input_ids[input_row],),
                        value=coefficient,
                    )
                )
                next_accumulator = f"{prefix}_sum{kernel_row}"
                nodes.append(
                    AffineNode(
                        id=next_accumulator,
                        operation="add",
                        inputs=(accumulator, product),
                    )
                )
                accumulator = next_accumulator
                coefficients[input_row] = coefficient
            output_ids.append(accumulator)
            reference.append((*coefficients, aligned_bias_codes[filter_lane]))

    graph = AffineGraph(
        input_ids=input_ids,
        nodes=tuple(nodes),
        output_ids=tuple(output_ids),
        modulus=modulus,
    )
    proof = prove_equivalent(graph, tuple(reference))
    operation_counts = {
        operation: sum(node.operation == operation for node in graph.nodes)
        for operation in ("constant", "multiply", "add")
    }
    depths = {input_id: 0 for input_id in graph.input_ids}
    fanout = {input_id: 0 for input_id in graph.input_ids}
    for node in graph.nodes:
        depths[node.id] = (
            0 if node.operation == "constant" else 1 + max(depths[i] for i in node.inputs)
        )
        fanout.setdefault(node.id, 0)
        for input_id in node.inputs:
            fanout[input_id] = fanout.get(input_id, 0) + 1
    return DirectSupertileAnalysis(
        graph=graph,
        proof=proof,
        summary=MappingProxyType(
            {
                "input_rows": input_rows,
                "convolution_rows": convolution_rows,
                "filter_lanes": filter_lanes,
                "output_values": len(output_ids),
                "constant_nodes": operation_counts["constant"],
                "multiply_nodes": operation_counts["multiply"],
                "add_nodes": operation_counts["add"],
                "depth": max(depths[output_id] for output_id in graph.output_ids),
                "max_fanout": max(fanout.values()),
            }
        ),
    )


def analyze_direct_parameters(
    model_facts: Mapping[str, Any],
    parameter_payload: ParameterPayload,
    *,
    accumulator_numeric: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze the selected direct realization from extracted model parameters."""

    weight_codes, bias_codes, convolution_stride, modulus, lowering = (
        _parameter_supertile_inputs(model_facts, parameter_payload, accumulator_numeric)
    )
    analysis = analyze_direct_supertile(
        weight_codes=weight_codes,
        aligned_bias_codes=bias_codes,
        convolution_stride=convolution_stride,
        modulus=modulus,
    )
    return {
        "kind": "direct",
        "policy": {"id": "phara-direct", "version": 1},
        "graph_sha256": analysis.proof.graph_sha256,
        "proof": {
            "status": analysis.proof.status,
            "identity": analysis.proof.identity,
            "modulus": analysis.proof.modulus,
        },
        "graph_summary": dict(analysis.summary),
    }


def analyze_da_parameters(
    model_facts: Mapping[str, Any],
    parameter_payload: ParameterPayload,
    *,
    accumulator_numeric: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze and serialize the coefficient-specific PHARA DA graph."""

    weight_codes, bias_codes, convolution_stride, modulus, input_bits, lowering = (
        _parameter_supertile_inputs(model_facts, parameter_payload, accumulator_numeric)
    )
    analysis = analyze_da_supertile(
        weight_codes=weight_codes,
        aligned_bias_codes=bias_codes,
        convolution_stride=convolution_stride,
        modulus=modulus,
        input_bits=input_bits,
    )
    return {
        "kind": "da",
        "policy": {"id": "phara-da-csd-cse", "version": DIGIT_SHARING},
        "graph_sha256": analysis.proof.graph_sha256,
        "proof": {
            "status": analysis.proof.status,
            "identity": analysis.proof.identity,
            "modulus": analysis.proof.modulus,
        },
        "graph_summary": dict(analysis.summary),
        "graph": _graph_to_dict(analysis.graph),
        **lowering,
    }


def analyze_hybrid_parameters(
    model_facts: Mapping[str, Any],
    parameter_payload: ParameterPayload,
    *,
    sharing: SharingPolicy = CURRENT_SHARING,
    accumulator_numeric: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze and serialize a DSP-bounded PHARA affine graph."""

    weight_codes, bias_codes, convolution_stride, modulus, input_bits, lowering = (
        _parameter_supertile_inputs(model_facts, parameter_payload, accumulator_numeric)
    )
    analysis = analyze_hybrid_supertile(
        weight_codes=weight_codes,
        aligned_bias_codes=bias_codes,
        convolution_stride=convolution_stride,
        modulus=modulus,
        input_bits=input_bits,
        dsp_product_budget=sharing.dsp_product_budget,
        policy_version=sharing.version,
    )
    return {
        "kind": "hybrid",
        "policy": {"id": "phara-hybrid-csd-cse-dsp", "version": sharing.version},
        "graph_sha256": analysis.proof.graph_sha256,
        "proof": {
            "status": analysis.proof.status,
            "identity": analysis.proof.identity,
            "modulus": analysis.proof.modulus,
        },
        "graph_summary": dict(analysis.summary),
        "graph": _graph_to_dict(analysis.graph),
        **lowering,
    }


def graph_lowering(
    input_numeric: Mapping[str, Any],
    accumulator_numeric: Mapping[str, Any],
    output_numeric: Mapping[str, Any],
) -> dict[str, Any]:
    """Return what the lowering of a fused graph must add to the plain form.

    The plain form reads signed input codes and writes accumulator codes
    straight into the convolution output.
    """
    needs = {
        "unsigned_input": not input_numeric["signed"],
        "output_cast": dict(accumulator_numeric) != dict(output_numeric),
    }
    required = {name: True for name, needed in needs.items() if needed}
    return {"lowering": required} if required else {}


def _parameter_supertile_inputs(
    model_facts: Mapping[str, Any],
    parameter_payload: ParameterPayload,
    accumulator_numeric: Mapping[str, Any] | None,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...], int, int, int, dict[str, Any]]:
    """Return the first convolution in the integer codes of its accumulator."""
    operations = {
        operation["id"]: operation for operation in model_facts["operations"]
    }
    tensors = {
        tensor["id"]: tensor
        for operation in model_facts["operations"]
        for tensor in operation["outputs"]
    }
    convolution = operations["conv2d_0"]
    parameters = parameter_payload.by_id()
    weight = parameters["conv2d_0:weight"]
    bias = parameters["conv2d_0:bias"]
    input_numeric = tensors[convolution["inputs"][0]]["numeric_type"]
    output_numeric = convolution["outputs"][0]["numeric_type"]
    accumulator = accumulator_numeric or output_numeric

    def fraction(numeric: Mapping[str, Any]) -> int:
        return numeric["width"] - numeric["integer"]

    shift = fraction(accumulator) - fraction(input_numeric) - fraction(weight.numeric_type)
    aligned_bias = np.asarray(bias.values) * (2.0 ** fraction(accumulator))
    if (
        shift < 0
        or accumulator["saturation"] not in (None, "WRAP")
        or not np.all(aligned_bias == np.rint(aligned_bias))
    ):
        message = "PHARA requires a wrapping accumulator that holds every product and bias exactly"
        raise CompatibilityError(message, findings=[{
            "code": "strategy.numeric.accumulator", "severity": "error",
            "operation_id": "conv2d_0", "message": message}])
    weight_codes = np.rint(
        np.asarray(weight.values) * (2.0 ** fraction(weight.numeric_type))
    ).astype(np.int64) * (1 << shift)
    weight_codes = weight_codes.reshape(
        convolution["attributes"]["filt_height"],
        convolution["attributes"]["n_filt"],
    )
    return (
        tuple(tuple(int(value) for value in row) for row in weight_codes),
        tuple(int(value) for value in np.rint(aligned_bias).astype(np.int64).reshape(-1)),
        convolution["attributes"]["stride_height"],
        1 << accumulator["width"],
        input_numeric["width"],
        graph_lowering(input_numeric, accumulator, output_numeric),
    )


def _graph_to_dict(graph: AffineGraph) -> dict[str, Any]:
    return {
        "input_ids": list(graph.input_ids),
        "nodes": [
            {
                "id": node.id,
                "operation": node.operation,
                "inputs": list(node.inputs),
                "value": node.value,
            }
            for node in graph.nodes
        ],
        "output_ids": list(graph.output_ids),
        "modulus": graph.modulus,
    }


def analyze_da_supertile(
    *,
    weight_codes: tuple[tuple[int, ...], ...],
    aligned_bias_codes: tuple[int, ...],
    convolution_stride: int,
    modulus: int,
    input_bits: int = 16,
) -> DaSupertileAnalysis:
    """Build and prove a multiplierless CSD/CSE realization."""

    graph, proof, summary = _analyze_csd_supertile(
        weight_codes=weight_codes,
        aligned_bias_codes=aligned_bias_codes,
        convolution_stride=convolution_stride,
        modulus=modulus,
        dsp_product_budget=0,
        input_bits=input_bits,
    )
    return DaSupertileAnalysis(graph, proof, summary)


def analyze_hybrid_supertile(
    *,
    weight_codes: tuple[tuple[int, ...], ...],
    aligned_bias_codes: tuple[int, ...],
    convolution_stride: int,
    modulus: int,
    dsp_product_budget: int,
    policy_version: int = DIGIT_SHARING,
    input_bits: int = 16,
) -> HybridSupertileAnalysis:
    """Build and prove a DSP-bounded CSD/CSE realization."""

    if dsp_product_budget < 0:
        raise ValueError("PHARA hybrid DSP product budget must be non-negative")
    graph, proof, summary = _analyze_csd_supertile(
        weight_codes=weight_codes,
        aligned_bias_codes=aligned_bias_codes,
        convolution_stride=convolution_stride,
        modulus=modulus,
        dsp_product_budget=dsp_product_budget,
        policy_version=policy_version,
        input_bits=input_bits,
    )
    return HybridSupertileAnalysis(graph, proof, summary)


def _analyze_csd_supertile(
    *,
    weight_codes: tuple[tuple[int, ...], ...],
    aligned_bias_codes: tuple[int, ...],
    convolution_stride: int,
    modulus: int,
    dsp_product_budget: int,
    convolution_rows: int = 2,
    balanced: bool = False,
    policy_version: int = DIGIT_SHARING,
    input_bits: int = 16,
) -> tuple[AffineGraph, AffineProof, Mapping[str, int]]:
    """Build the shared affine graph used by DA and hybrid realizations.

    `input_bits` only weighs which pairs are shared first.
    """

    if policy_version not in (WHOLE_PRODUCT_SHARING, DIGIT_SHARING):
        raise ValueError(f"Constant matrix sharing version {policy_version} is not known")
    kernel_rows = len(weight_codes)
    filter_lanes = len(aligned_bias_codes)
    input_rows = kernel_rows + (convolution_rows - 1) * convolution_stride
    input_ids = tuple(f"x{row}" for row in range(input_rows))
    outputs: list[tuple[str, dict[int, int], int]] = []
    reference = []
    for convolution_row in range(convolution_rows):
        input_offset = convolution_row * convolution_stride
        for filter_lane in range(filter_lanes):
            coefficients = {
                input_offset + kernel_row: coefficient
                for kernel_row in range(kernel_rows)
                if (coefficient := _centered_code(weight_codes[kernel_row][filter_lane], modulus))
            }
            bias = _centered_code(aligned_bias_codes[filter_lane], modulus)
            outputs.append((f"y{convolution_row}_f{filter_lane}", coefficients, bias))
            reference.append((*(coefficients.get(row, 0) for row in range(input_rows)), bias))
    product_demands: Counter[tuple[int, int]] = Counter(
        product for _, coefficients, _ in outputs for product in coefficients.items()
    )
    dsp_products = frozenset(
        sorted(
            (
                product
                for product in product_demands
                if len(_canonical_signed_digits(product[1])) - 1 >= 2
            ),
            key=lambda product: (
                -(len(_canonical_signed_digits(product[1])) - 1),
                -product_demands[product],
                input_ids[product[0]],
                product[1],
            ),
        )[:dsp_product_budget]
    )
    if policy_version == DIGIT_SHARING:
        shared = share_digits(input_ids=input_ids, input_bits=input_bits, outputs=outputs, multiplied=dsp_products,
                              modulus=modulus, digits=_canonical_signed_digits)
        nodes = [AffineNode(*node) for node in shared.nodes]
        output_ids, shared_pair_uses = shared.output_ids, shared.shared_uses
    else:
        nodes, output_ids, shared_pair_uses = _share_whole_products(input_ids, outputs, dsp_products, modulus, balanced)

    graph = AffineGraph(input_ids, tuple(nodes), tuple(output_ids), modulus)
    proof = prove_equivalent(graph, tuple(reference))
    operations = ("shift", "add", "subtract", "negate", "constant", "multiply")
    operation_counts = {
        operation: sum(node.operation == operation for node in graph.nodes)
        for operation in operations
    }
    # Version 1 counted a shift as a level; it is wiring.
    wiring = {"constant", "shift"} if policy_version == DIGIT_SHARING else {"constant"}
    depths = {input_id: 0 for input_id in graph.input_ids}
    fanout = {input_id: 0 for input_id in graph.input_ids}
    for node in graph.nodes:
        depths[node.id] = max((depths[i] for i in node.inputs), default=0) + (node.operation not in wiring)
        fanout.setdefault(node.id, 0)
        for input_id in node.inputs:
            fanout[input_id] = fanout.get(input_id, 0) + 1
    for output_id in graph.output_ids:
        fanout[output_id] = fanout.get(output_id, 0) + 1
    summary = {
        "input_rows": input_rows,
        "convolution_rows": convolution_rows,
        "filter_lanes": filter_lanes,
        "output_values": len(output_ids),
        "shift_nodes": operation_counts["shift"],
        "add_nodes": operation_counts["add"],
        "subtract_nodes": operation_counts["subtract"],
        "negate_nodes": operation_counts["negate"],
        "constant_nodes": operation_counts["constant"],
        "depth": max(depths[output_id] for output_id in graph.output_ids),
        "max_fanout": max(fanout.values()),
        "shared_product_uses": sum(product_demands.values()) - len(product_demands),
        "shared_pair_uses": shared_pair_uses,
    }
    if dsp_product_budget:
        summary.update(
            {
                "multiply_nodes": operation_counts["multiply"],
                "dsp_product_budget": dsp_product_budget,
                "dsp_product_uses": sum(
                    product_demands[product] for product in dsp_products
                ),
            }
        )
    return graph, proof, MappingProxyType(summary)


def _share_whole_products(
    input_ids: tuple[str, ...],
    outputs: list[tuple[str, dict[int, int], int]],
    multiplied: frozenset[tuple[int, int]],
    modulus: int,
    balanced: bool,
) -> tuple[list[AffineNode], list[str], int]:
    """Sharing version 1: build each product once, then share pairs of whole terms."""

    dsp_products = {(input_ids[index], coefficient) for index, coefficient in multiplied}
    nodes: list[AffineNode] = []
    shifted_nodes: dict[tuple[str, int], str] = {}
    product_nodes: dict[tuple[str, int], str] = {}
    constant_nodes: dict[int, str] = {}
    pair_nodes: dict[tuple[str, str, str], str] = {}
    output_ids: list[str] = []
    shared_pair_uses = 0

    def combine(operation: str, left: str, right: str, node_id: str) -> str:
        nonlocal shared_pair_uses
        operands = tuple(sorted((left, right))) if operation == "add" else (left, right)
        key = (operation, *operands)
        if key in pair_nodes:
            shared_pair_uses += 1
            return pair_nodes[key]
        nodes.append(AffineNode(node_id, operation, operands))
        pair_nodes[key] = node_id
        return node_id

    def shifted(input_id: str, amount: int) -> str:
        if amount == 0:
            return input_id
        key = (input_id, amount)
        if key not in shifted_nodes:
            node_id = f"{input_id}_shift{amount}"
            nodes.append(
                AffineNode(
                    id=node_id,
                    operation="shift",
                    inputs=(input_id,),
                    value=amount,
                )
            )
            shifted_nodes[key] = node_id
        return shifted_nodes[key]

    def product(input_id: str, coefficient: int) -> str:
        key = (input_id, coefficient)
        if key in product_nodes:
            return product_nodes[key]
        if key in dsp_products:
            node_id = f"{input_id}_c{coefficient}_dsp"
            nodes.append(
                AffineNode(
                    id=node_id,
                    operation="multiply",
                    inputs=(input_id,),
                    value=coefficient,
                )
            )
            product_nodes[key] = node_id
            return node_id
        digits = _canonical_signed_digits(coefficient)
        positive = [shifted(input_id, shift) for shift, sign in digits if sign > 0]
        negative = [shifted(input_id, shift) for shift, sign in digits if sign < 0]
        if positive:
            accumulator = positive[0]
            for ordinal, term in enumerate(positive[1:], start=1):
                node_id = f"{input_id}_c{coefficient}_positive{ordinal}"
                accumulator = combine("add", accumulator, term, node_id)
        else:
            accumulator = f"{input_id}_c{coefficient}_negate"
            nodes.append(AffineNode(accumulator, "negate", (negative[0],)))
            negative = negative[1:]
        for ordinal, term in enumerate(negative, start=1):
            node_id = f"{input_id}_c{coefficient}_negative{ordinal}"
            accumulator = combine("subtract", accumulator, term, node_id)
        product_nodes[key] = accumulator
        return accumulator

    def constant(value: int) -> str:
        if value not in constant_nodes:
            node_id = f"constant{len(constant_nodes)}"
            nodes.append(AffineNode(node_id, "constant", (), value))
            constant_nodes[value] = node_id
        return constant_nodes[value]

    expressions: list[list[str]] = []
    for _, coefficients, bias in outputs:
        terms = [product(input_ids[index], coefficient) for index, coefficient in coefficients.items()]
        if bias or not terms:
            terms.append(constant(bias))
        expressions.append(terms)

    cse_ordinal = 0
    while True:
        pair_occurrences: dict[tuple[str, str], set[int]] = {}
        for expression_index, terms in enumerate(expressions):
            for left_index in range(len(terms)):
                for right_index in range(left_index + 1, len(terms)):
                    pair = tuple(sorted((terms[left_index], terms[right_index])))
                    pair_occurrences.setdefault(pair, set()).add(expression_index)
        candidates = [
            (pair, indexes)
            for pair, indexes in pair_occurrences.items()
            if len(indexes) >= 2
        ]
        if not candidates:
            break
        pair, indexes = min(
            candidates,
            key=lambda candidate: (
                -(len(candidate[1]) - 1) * modulus.bit_length(),
                candidate[0],
            ),
        )
        node_id = f"cse{cse_ordinal}"
        cse_ordinal += 1
        key = ("add", *pair)
        if key in pair_nodes:
            shared = pair_nodes[key]
        else:
            nodes.append(AffineNode(node_id, "add", pair))
            pair_nodes[key] = node_id
            shared = node_id
        shared_pair_uses += len(indexes) - 1
        for expression_index in indexes:
            terms = expressions[expression_index]
            left_index = terms.index(pair[0])
            terms.pop(left_index)
            right_index = terms.index(pair[1])
            terms.pop(right_index)
            terms.append(shared)

    for output_name, terms in zip((name for name, _, _ in outputs), expressions):
        if balanced:
            level = 0
            while len(terms) > 1:
                terms = [combine("add", terms[i], terms[i + 1], f"{output_name}_tree{level}_{i}")
                         if i + 1 < len(terms) else terms[i] for i in range(0, len(terms), 2)]
                level += 1
        accumulator = terms[0]
        for ordinal, term in enumerate(terms[1:], start=1):
            accumulator = combine(
                "add", accumulator, term, f"{output_name}_sum{ordinal}"
            )
        output_ids.append(accumulator)

    return nodes, output_ids, shared_pair_uses


def analyze_constant_matrix(*, weight_codes, aligned_bias_codes, modulus,
                            dsp_product_budget=0, row_offset=0, output_rows=1,
                            policy_version=DIGIT_SHARING, input_bits=16):
    """Reuse PHARA's shared arithmetic and proof for a flattened channel matrix."""
    graph, proof, summary = _analyze_csd_supertile(
        weight_codes=weight_codes, aligned_bias_codes=aligned_bias_codes,
        convolution_stride=row_offset, modulus=modulus,
        dsp_product_budget=dsp_product_budget, convolution_rows=output_rows, balanced=True,
        policy_version=policy_version, input_bits=input_bits,
    )
    return HybridSupertileAnalysis(graph, proof, summary)


def _canonical_signed_digits(value: int) -> tuple[tuple[int, int], ...]:
    sign = -1 if value < 0 else 1
    remaining = abs(value)
    digits = []
    shift = 0
    while remaining:
        if remaining & 1:
            digit = 2 - (remaining & 3)
            digits.append((shift, digit * sign))
            remaining -= digit
        remaining >>= 1
        shift += 1
    return tuple(digits)


def _centered_code(value: int, modulus: int) -> int:
    normalized = value % modulus
    return normalized - modulus if normalized >= modulus // 2 else normalized


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
