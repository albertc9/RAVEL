"""Compose selected native calls, RAVEL stages and explicit stream bridges."""

from collections.abc import Mapping
from pathlib import Path
import re
from math import prod
from typing import Any

from ...domain import ParameterPayload
from ...exceptions import ProjectGenerationError
from ..ownership import SourceStep
from .renderer import render_aria_project
from .windows import LOWERINGS, SOURCE as WINDOW_SOURCE, finish_struct
from .affine import SOURCE as AFFINE_SOURCE, matrix_struct
from . import dense as dense_matrix


def render_project(path: Path, name: str, design: Mapping[str, Any], parameters: ParameterPayload) -> tuple[SourceStep, ...]:
    if design["strategy"]["id"] != "aria-composed":
        return (SourceStep("legacy-template-adapter", 1, tuple(render_aria_project(path, name, design, parameters))),)
    managed = render_aria_project(path, name, design, parameters)
    rendering = design["rendering"]
    native = rendering["native_operations"]
    legacy = rendering["operations"]
    plan = design["implementation_plan"]
    payload = parameters.by_id()
    input_binding = native[design["stages"][0]["input"]["tensor_id"].split(":")[0]]
    output_binding = native[design["stages"][-1]["operation_ids"][-1]]
    current_symbol = input_binding["output_symbol"]
    current_type = rendering["types"]["input_wide"]
    current_contract = design["stages"][0]["input"]
    declarations = []
    calls = []
    typedefs = []
    bridge_index = 0

    def stream(type_name, symbol):
        declarations.extend([f'    hls::stream<{type_name}> {symbol}("{symbol}");',
                             f'    #pragma HLS STREAM variable={symbol} depth={design["streaming"]["fifo_depth_words"]}'])

    def observe(tensor_id, symbol, shape):
        calls.append(f"    // RAVEL_OBSERVE {tensor_id} {symbol} {prod(shape)}")

    conversion = rendering.get("input_conversion")
    port_type = conversion["source_type"] if conversion else current_type
    if conversion:
        stream(current_type, conversion["stream"])
        calls.append(f"    nnet::convert_input<{port_type}, {current_type}, {conversion['words']}>({current_symbol}, {conversion['stream']});")
        current_symbol = conversion["stream"]

    for stage in design["stages"]:
        if current_contract != stage["input"]:
            bridge = next((item for item in design["bridges"] if item["input"] == current_contract and item["output"] == stage["input"]), None)
            if bridge is None:
                raise ProjectGenerationError("Composed stage has no resolved endpoint bridge")
            target = bridge["output"]
            binding = native[target["tensor_id"].split(":")[0]]
            bridge_type = f"ravel_bridge_{bridge_index}_t"
            symbol = f"ravel_bridge_{bridge_index}"
            typedefs.append(f"typedef nnet::array<{binding['output_precision_cpp']}, {target['lanes']}> {bridge_type};")
            stream(bridge_type, symbol)
            count = 1
            for extent in target["shape"]:
                count *= extent
            calls.append(f"    ravel::repack<{current_type}, {bridge_type}, {count}, {bridge['schedule']['lanes_per_cycle']}>({current_symbol}, {symbol});")
            current_symbol, current_type = symbol, bridge_type
            observe(target["tensor_id"], current_symbol, target["shape"])
            bridge_index += 1
        strategy = stage["strategy"]["id"]
        if strategy in LOWERINGS:
            current_symbol, current_type = LOWERINGS[strategy](
                stage, native, payload, current_symbol, current_type, stream, observe, calls, typedefs)
        elif strategy in {"aria-wide-stream", "phara"}:
            convolution, activation, pooling = stage["operation_ids"]
            conv = legacy[convolution]
            relu = legacy[activation]
            pool = legacy[pooling]
            conv_type = rendering["types"]["convolution_wide"]
            relu_type = rendering["types"]["activation_wide"]
            pool_type = rendering["types"]["pooling_wide"]
            conv_symbol = rendering["streams"]["convolution"]
            relu_symbol = rendering["streams"]["activation"]
            pool_symbol = rendering["streams"]["pooling"]
            stream(pool_type, pool_symbol)
            weight, bias = payload[f"{convolution}:weight"], payload[f"{convolution}:bias"]
            if strategy == "phara":
                calls.append(f"    nnet::{rendering['phara_fused_function']}<{current_type}, {conv_type}, {relu_type}, {pool_type}, {conv['config_symbol']}, {pool['config_symbol']}>({current_symbol}, {pool_symbol}, {weight.symbol}, {bias.symbol});")
            else:
                stream(conv_type, conv_symbol)
                stream(relu_type, relu_symbol)
                calls.extend([
                    f"    nnet::{rendering['first_convolution_function']}<{current_type}, {conv_type}, {conv['config_symbol']}>({current_symbol}, {conv_symbol}, {weight.symbol}, {bias.symbol});",
                    f"    // RAVEL_OBSERVE {convolution}:out0 {conv_symbol} {prod(native[convolution]['output_shape'])}",
                    f"    nnet::relu<{conv_type}, {relu_type}, {relu['config_symbol']}>({conv_symbol}, {relu_symbol});",
                    f"    // RAVEL_OBSERVE {activation}:out0 {relu_symbol} {prod(native[activation]['output_shape'])}",
                    f"    nnet::maxpool2d_wide_nonoverlap_cl<{relu_type}, {pool_type}, {pool['config_symbol']}>({relu_symbol}, {pool_symbol});",
                ])
            current_symbol, current_type = pool_symbol, pool_type
        elif strategy == "aria-dense-matrix":
            call, current_symbol, current_type = dense_matrix.emit_matrix(
                stage, native, payload, current_symbol, current_type, stream)
            calls.append(call)
        elif strategy in {"hls4ml-temporal-block", "hls4ml-head-tail"}:
            for operation_id in stage["operation_ids"]:
                binding = native[operation_id]
                if binding is not output_binding:
                    stream(binding["output_type"], binding["output_symbol"])
                native_call = binding["native_call"]
                if not isinstance(native_call, str):
                    raise ProjectGenerationError("Delegated operation has no qualified native call")
                native_call = re.sub(r"\b" + re.escape(binding["input_symbol"]) + r"\b", current_symbol, native_call)
                calls.append("    " + native_call)
                current_symbol, current_type = binding["output_symbol"], binding["output_type"]
                if operation_id != stage["operation_ids"][-1]:
                    # Native intermediates are also observed when checking a composed block.
                    output_count = rendering["native_operations"][operation_id]["output_shape"]
                    observe(f"{operation_id}:out0", current_symbol, output_count)
        elif strategy == "identity-layout-view":
            pass
        elif strategy == "aria-dense-wide":
            operation_id = stage["operation_ids"][0]
            binding = native[operation_id]
            weight, bias = payload[f"{operation_id}:weight"], payload[f"{operation_id}:bias"]
            calls.append(f"    nnet::dense_wide_stream<{current_type}, {binding['output_type']}, {binding['config_symbol']}>({current_symbol}, {binding['output_symbol']}, {weight.symbol}_ravel_packed, {bias.symbol});")
            current_symbol, current_type = binding["output_symbol"], binding["output_type"]
        else:
            raise ProjectGenerationError(f"Unknown composed strategy: {strategy}")
        current_contract = stage["output"]
        observe(current_contract["tensor_id"], current_symbol, current_contract["shape"])

    wide = next((stage for stage in design["stages"] if stage["strategy"]["id"] == "aria-dense-wide"), None)
    matrices_dense = [stage for stage in design["stages"] if stage["strategy"]["id"] == "aria-dense-matrix"]
    dense_weight = payload[f"{wide['operation_ids'][0]}:weight"] if wide else None
    matrix_weights = [payload[f"{stage['operation_ids'][0]}:weight"] for stage in matrices_dense]
    loads = [f'        nnet::load_weights_from_txt<{tensor.type_name}, {tensor.values.size}>({tensor.symbol}, "{tensor.symbol}.txt");'
             for tensor in parameters.tensors]
    window_header = "firmware/nnet_utils/ravel_windows.h"
    generated_windows = any(stage["strategy"]["id"] in LOWERINGS for stage in design["stages"])
    matrices = [stage for stage in design["stages"] if stage["strategy"]["id"] == "aria-affine-window"]
    affine_header = "firmware/nnet_utils/ravel_affine.h"
    text = '\n'.join([
        f'#include "{name}.h"', '#include "parameters.h"', '#include "nnet_utils/nnet_aria.h"',
        '#include "nnet_utils/ravel_bridges.h"',
        *([f'#include "weights/{dense_weight.symbol}_ravel_packed.h"'] if wide else []),
        *(['#include "nnet_utils/ravel_dense.h"'] if matrices_dense else []),
        *(f'#include "weights/{weight.symbol}_ravel_matrix.h"' for weight in matrix_weights),
        *(['#include "nnet_utils/ravel_windows.h"'] if generated_windows else []),
        *(['#include "nnet_utils/ravel_affine.h"'] if matrices else []),
        *filter(None, (finish_struct(stage, native) for stage in design["stages"])),
        f'void {name}(hls::stream<{port_type}> &{input_binding["output_symbol"]}, hls::stream<{output_binding["output_type"]}> &{output_binding["output_symbol"]}) {{',
        f'    #pragma HLS INTERFACE axis port={input_binding["output_symbol"]},{output_binding["output_symbol"]}',
        '    #pragma HLS DATAFLOW', '#ifndef __SYNTHESIS__', '    static bool loaded = false;',
        '    if (!loaded) {', *loads, '        loaded = true;', '    }', '#endif',
        *declarations, *calls, '}', '',
    ])
    (path / f"firmware/{name}.cpp").write_text(text)
    defines = path / "firmware/defines.h"
    body, marker, suffix = defines.read_text().rpartition("#endif")
    if not marker:
        raise ProjectGenerationError("Composed defines have no include guard")
    defines.write_text(body + "\n".join(typedefs) + "\n#endif" + suffix)
    bridge_header = "firmware/nnet_utils/ravel_bridges.h"
    (path / bridge_header).write_text(BRIDGE_SOURCE)
    if generated_windows:
        (path / window_header).write_text(WINDOW_SOURCE)
    if matrices:
        (path / affine_header).write_text("\n".join([
            "#ifndef RAVEL_AFFINE_H_", "#define RAVEL_AFFINE_H_",
            *(matrix_struct(stage["arithmetic"], f"ravel_matrix_{stage['operation_ids'][0]}") for stage in matrices),
            AFFINE_SOURCE, "#endif", ""]))
    top_paths = (f"firmware/{name}.cpp", "firmware/defines.h")
    dense_paths = (f"firmware/weights/{dense_weight.symbol}_ravel_packed.h",) if wide else ()
    matrix_paths = []
    if matrices_dense:
        (path / dense_matrix.HEADER).write_text(dense_matrix.source([stage["dense"] for stage in matrices_dense]))
        matrix_paths.append(dense_matrix.HEADER)
        for stage, weight in zip(matrices_dense, matrix_weights):
            relative = dense_matrix.weights_path(weight)
            (path / relative).parent.mkdir(parents=True, exist_ok=True)
            (path / relative).write_text(dense_matrix.weights_header(weight, stage["dense"]))
            matrix_paths.append(relative)
    return (
        SourceStep("legacy-template-adapter", 1, tuple(sorted(set(managed) - {*top_paths, *dense_paths}))),
        SourceStep("compose-top-and-contracts", 1, top_paths),
        SourceStep("lossless-stream-repack", 2, (bridge_header,)),
        *((SourceStep("dense-rom-packing", 1, dense_paths),) if wide else ()),
        *((SourceStep("dense-matrix-rom-and-accumulators", 1, tuple(matrix_paths)),) if matrix_paths else ()),
        *((SourceStep("captured-window-positions", 1, (window_header,)),) if generated_windows else ()),
        *((SourceStep("constant-matrix-csd-cse-dsp", 1, (affine_header,)),) if matrices else ()),
    )


BRIDGE_SOURCE = '''#ifndef RAVEL_BRIDGES_H_
#define RAVEL_BRIDGES_H_
#include "hls_stream.h"
namespace ravel {
template<class IN, class OUT, unsigned COUNT, unsigned LANES>
void repack(hls::stream<IN>& input, hls::stream<OUT>& output) {
    typedef typename IN::value_type input_value;
    typedef typename OUT::value_type output_value;
    static_assert(input_value::width == output_value::width, "Bridge must preserve scalar bits");
    IN incoming;
    OUT outgoing;
    #pragma HLS ARRAY_PARTITION variable=incoming complete dim=0
    #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
    static_assert(LANES > 0 && IN::size % LANES == 0 && OUT::size % LANES == 0, "Invalid bridge lane schedule");
BridgeCodes:
    for (unsigned i = 0; i < COUNT; i += LANES) {
        #pragma HLS PIPELINE II=1
        if (i % IN::size == 0) incoming = input.read();
        if (i % OUT::size == 0) {
            for (unsigned lane = 0; lane < OUT::size; ++lane) {
                #pragma HLS UNROLL
                outgoing[lane] = 0;
            }
        }
        for (unsigned lane = 0; lane < LANES; ++lane) {
            #pragma HLS UNROLL
            if (i + lane < COUNT)
                outgoing[(i + lane) % OUT::size].range(input_value::width - 1, 0) = incoming[(i + lane) % IN::size].range(input_value::width - 1, 0);
        }
        if ((i + LANES) % OUT::size == 0 || i + LANES >= COUNT) output.write(outgoing);
    }
}
}
#endif
'''
