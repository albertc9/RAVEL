"""Lower a proven matrix without choosing arithmetic or scheduling policies."""

import re

from ...exceptions import ProjectGenerationError


_EXPRESSIONS = {
    "constant": lambda operands, value: str(value),
    "multiply": lambda operands, value: f"{operands[0]} * ({value})",
    "shift": lambda operands, value: f"{operands[0]} << {value}",
    "add": lambda operands, value: f"{operands[0]} + {operands[1]}",
    "subtract": lambda operands, value: f"{operands[0]} - {operands[1]}",
    "negate": lambda operands, value: f"-{operands[0]}",
}


def matrix_struct(arithmetic, symbol):
    if arithmetic["proof"]["status"] != "proven":
        raise ProjectGenerationError("Constant matrix requires an exact modular proof")
    graph = arithmetic["graph"]
    width = arithmetic["accumulator_numeric"]["width"]
    source = arithmetic["input_numeric"]
    code_type = "ap_int" if source["signed"] else "ap_uint"
    ids = {name: re.sub(r"\W", "_", name) for name in (
        *graph["input_ids"], *(node["id"] for node in graph["nodes"]))}
    lines = [f"struct {symbol} {{", "template<class SCALAR, class MULT>",
             "static void apply(SCALAR *input, typename MULT::accum_t *output) {",
             "#pragma HLS INLINE", f"typedef ap_int<{width}> code_t;"]
    for index, name in enumerate(graph["input_ids"]):
        lines.extend([f"{code_type}<{source['width']}> {ids[name]}_raw;",
                      f"{ids[name]}_raw.range({source['width'] - 1}, 0) = input[{index}].range({source['width'] - 1}, 0);",
                      f"code_t {ids[name]} = {ids[name]}_raw;"])
    for node in graph["nodes"]:
        operands = [ids[name] for name in node["inputs"]]
        expression = _EXPRESSIONS[node["operation"]](operands, node["value"])
        lines.append(f"code_t {ids[node['id']]} = {expression};")
        if node["operation"] == "multiply":
            lines.append(f"#pragma HLS BIND_OP variable={ids[node['id']]} op=mul impl=dsp")
    for index, name in enumerate(graph["output_ids"]):
        lines.append(f"output[{index}].range({width - 1}, 0) = {ids[name]}.range({width - 1}, 0);")
    return "\n".join([*lines, "}", "};"])


SOURCE = r'''
namespace ravel {
template<class IN, class OUT, class CONFIG, unsigned POSITIONS, class ARITHMETIC>
void scheduled_affine_conv(hls::stream<IN>& input, hls::stream<OUT>& output) {
    typedef typename IN::value_type scalar;
    typedef convolution_output<CONFIG, typename OUT::value_type> written;
    typedef typename CONFIG::mult_config MULT;
    static scalar history[CONFIG::filt_height][CONFIG::in_width][CONFIG::n_chan];
    #pragma HLS ARRAY_PARTITION variable=history complete dim=0
    unsigned row=0, column=0, phase=0;
AffineWords:
    for (unsigned word=0; word<CONFIG::in_height*CONFIG::in_width/POSITIONS; ++word) {
        #pragma HLS PIPELINE II=1
        IN incoming=input.read();
        scalar window[POSITIONS][CONFIG::filt_height*CONFIG::n_chan];
        #pragma HLS ARRAY_PARTITION variable=window complete dim=0
        for(unsigned position=0; position<POSITIONS; ++position) {
            #pragma HLS UNROLL
            for(unsigned tap=0; tap<CONFIG::filt_height; ++tap) {
                #pragma HLS UNROLL
                for(unsigned channel=0; channel<CONFIG::n_chan; ++channel) {
                    #pragma HLS UNROLL
                    window[position][tap*CONFIG::n_chan+channel] =
                        tap+1==CONFIG::filt_height ? incoming[position*CONFIG::n_chan+channel]
                        : history[tap+1][column+position][channel];
                    history[tap][column+position][channel]=window[position][tap*CONFIG::n_chan+channel];
                }
            }
        }
        if(row+1>=CONFIG::filt_height && phase==0) {
            OUT outgoing;
            #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
            for(unsigned position=0; position<POSITIONS; ++position) {
                #pragma HLS UNROLL
                typename MULT::accum_t sums[MULT::n_out];
                #pragma HLS ARRAY_PARTITION variable=sums complete dim=0
                ARITHMETIC::template apply<scalar, MULT>(window[position], sums);
                for(unsigned f=0; f<MULT::n_out; ++f) {
                    #pragma HLS UNROLL
                    outgoing[position*CONFIG::n_filt+f]=written::finish(nnet::cast<scalar, typename written::type, MULT>(sums[f]));
                }
            }
            output.write(outgoing);
        }
        column+=POSITIONS;
        if(column==CONFIG::in_width) {
            column=0;
            ++row;
            if(row>=CONFIG::filt_height)
                phase=phase+1==CONFIG::stride_height ? 0 : phase+1;
        }
    }
}
// A fixed number of position engines processes one accepted word in phases.
// The external word width and order are independent of arithmetic reuse.
template<class IN, class OUT, class CONFIG, unsigned POSITIONS, class ARITHMETIC, unsigned REUSE>
void shared_conv(hls::stream<IN>& input, hls::stream<OUT>& output) {
    static_assert(POSITIONS % REUSE == 0, "Reuse must divide position lanes");
    typedef typename IN::value_type scalar;
    typedef convolution_output<CONFIG, typename OUT::value_type> written;
    typedef typename CONFIG::mult_config MULT;
    const unsigned ENGINES = POSITIONS / REUSE;
    const unsigned STEPS = (CONFIG::in_height + CONFIG::out_height * (REUSE - 1)) * CONFIG::in_width / POSITIONS;
    static scalar history[CONFIG::filt_height][CONFIG::in_width][CONFIG::n_chan];
    scalar window[POSITIONS][CONFIG::filt_height*CONFIG::n_chan];
    OUT outgoing;
    #pragma HLS ARRAY_PARTITION variable=history complete dim=0
    #pragma HLS ARRAY_PARTITION variable=window complete dim=0
    #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
    unsigned row=0, column=0, phase=0, reuse_phase=0;
ReusePhases:
    for (unsigned step=0; step<STEPS; ++step) {
        #pragma HLS PIPELINE II=1
        bool ready = row+1>=CONFIG::filt_height && phase==0;
        if (reuse_phase==0) {
            IN incoming=input.read();
            for(unsigned position=0; position<POSITIONS; ++position) {
                #pragma HLS UNROLL
                for(unsigned tap=0; tap<CONFIG::filt_height; ++tap) {
                    #pragma HLS UNROLL
                    for(unsigned channel=0; channel<CONFIG::n_chan; ++channel) {
                        #pragma HLS UNROLL
                        window[position][tap*CONFIG::n_chan+channel] =
                            tap+1==CONFIG::filt_height ? incoming[position*CONFIG::n_chan+channel]
                            : history[tap+1][column+position][channel];
                        history[tap][column+position][channel]=window[position][tap*CONFIG::n_chan+channel];
                    }
                }
            }
        }
        if(ready) {
            for(unsigned engine=0; engine<ENGINES; ++engine) {
                #pragma HLS UNROLL
                typename MULT::accum_t sums[MULT::n_out];
                #pragma HLS ARRAY_PARTITION variable=sums complete dim=0
                unsigned position=reuse_phase*ENGINES+engine;
                ARITHMETIC::template apply<scalar, MULT>(window[position], sums);
                for(unsigned f=0; f<MULT::n_out; ++f) {
                    #pragma HLS UNROLL
                    outgoing[position*CONFIG::n_filt+f]=written::finish(nnet::cast<scalar, typename written::type, MULT>(sums[f]));
                }
            }
            if(reuse_phase+1==REUSE) output.write(outgoing);
        }
        if(!ready || reuse_phase+1==REUSE) {
            reuse_phase=0;
            column+=POSITIONS;
            if(column==CONFIG::in_width) {
                column=0;
                ++row;
                if(row>=CONFIG::filt_height)
                    phase=phase+1==CONFIG::stride_height ? 0 : phase+1;
            }
        } else ++reuse_phase;
    }
}

// A strided convolution completes a window on some of its rows only. Its
// engines finish the positions of that window in the rows that follow: phase p
// reads the kept history p rows later, so no window has to be stored.
template<class IN, class OUT, class CONFIG, unsigned POSITIONS, class ARITHMETIC, unsigned REUSE>
void interleaved_conv(hls::stream<IN>& input, hls::stream<OUT>& output) {
    static_assert(POSITIONS % REUSE == 0 && REUSE > 1 && REUSE <= CONFIG::stride_height, "The phases of a window end before the next one");
    typedef typename IN::value_type scalar;
    typedef convolution_output<CONFIG, typename OUT::value_type> written;
    typedef typename CONFIG::mult_config MULT;
    const unsigned ENGINES = POSITIONS / REUSE;
    const unsigned KERNEL = CONFIG::filt_height;
    const unsigned WORDS = CONFIG::in_width / POSITIONS;
    const unsigned FOLLOWING = CONFIG::in_height - ((CONFIG::out_height - 1) * CONFIG::stride_height + KERNEL);
    const unsigned ROWS = CONFIG::in_height + (REUSE - 1 > FOLLOWING ? REUSE - 1 - FOLLOWING : 0);
    // The last accepted rows, oldest first.
    static scalar history[KERNEL + REUSE - 2][CONFIG::in_width][CONFIG::n_chan];
    typename OUT::value_type finished[WORDS][POSITIONS * CONFIG::n_filt];
    #pragma HLS ARRAY_PARTITION variable=history complete dim=0
    #pragma HLS ARRAY_PARTITION variable=finished complete dim=0
    unsigned row = 0, word = 0, stride = 0, phase = REUSE;
InterleavedRows:
    for (unsigned step = 0; step < ROWS * WORDS; ++step) {
        #pragma HLS PIPELINE II=1
        if (word == 0) {
            const bool complete = row + 1 >= KERNEL && stride == 0;
            if (complete) phase = 0;
            else if (phase < REUSE) ++phase;
            if (row + 1 >= KERNEL) stride = stride + 1 == CONFIG::stride_height ? 0 : stride + 1;
        }
        IN incoming;
        #pragma HLS ARRAY_PARTITION variable=incoming complete dim=0
        if (row < CONFIG::in_height) incoming = input.read();
        const unsigned column = word * POSITIONS;
        scalar window[ENGINES][KERNEL * CONFIG::n_chan];
        #pragma HLS ARRAY_PARTITION variable=window complete dim=0
        for (unsigned engine = 0; engine < ENGINES; ++engine) {
            #pragma HLS UNROLL
            for (unsigned tap = 0; tap < KERNEL; ++tap) {
                #pragma HLS UNROLL
                for (unsigned channel = 0; channel < CONFIG::n_chan; ++channel) {
                    #pragma HLS UNROLL
                    scalar selected = 0;
                    for (unsigned turn = 0; turn < REUSE; ++turn) {
                        #pragma HLS UNROLL
                        const unsigned position = turn * ENGINES + engine;
                        const unsigned age = REUSE - 1 - turn + tap;
                        const scalar value = age == KERNEL + REUSE - 2 ? incoming[position * CONFIG::n_chan + channel]
                            : history[age == KERNEL + REUSE - 2 ? 0 : age][column + position][channel];
                        if (turn == 0 || phase == turn) selected = value;
                    }
                    window[engine][tap * CONFIG::n_chan + channel] = selected;
                }
            }
        }
        OUT outgoing;
        #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
        for (unsigned lane = 0; lane < POSITIONS * CONFIG::n_filt; ++lane) {
            #pragma HLS UNROLL
            outgoing[lane] = finished[word][lane];
        }
        for (unsigned engine = 0; engine < ENGINES; ++engine) {
            #pragma HLS UNROLL
            typename MULT::accum_t sums[MULT::n_out];
            #pragma HLS ARRAY_PARTITION variable=sums complete dim=0
            ARITHMETIC::template apply<scalar, MULT>(window[engine], sums);
            for (unsigned f = 0; f < MULT::n_out; ++f) {
                #pragma HLS UNROLL
                const typename OUT::value_type value = written::finish(nnet::cast<scalar, typename written::type, MULT>(sums[f]));
                for (unsigned turn = 0; turn < REUSE; ++turn) {
                    #pragma HLS UNROLL
                    const unsigned lane = (turn * ENGINES + engine) * CONFIG::n_filt + f;
                    if (turn + 1 == REUSE) outgoing[lane] = value;
                    else if (phase == turn) finished[word][lane] = value;
                }
            }
        }
        for (unsigned position = 0; position < POSITIONS; ++position) {
            #pragma HLS UNROLL
            for (unsigned channel = 0; channel < CONFIG::n_chan; ++channel) {
                #pragma HLS UNROLL
                for (unsigned age = 0; age + 1 < KERNEL + REUSE - 2; ++age) {
                    #pragma HLS UNROLL
                    history[age][column + position][channel] = history[age + 1][column + position][channel];
                }
                history[KERNEL + REUSE - 3][column + position][channel] = incoming[position * CONFIG::n_chan + channel];
            }
        }
        if (phase + 1 == REUSE) output.write(outgoing);
        if (word + 1 == WORDS) {
            word = 0;
            ++row;
        } else ++word;
    }
}

}
'''


# Keep word framing and nonlinear boundaries in the shared block emitter.
def emit_affine(stage, native, payload, current_symbol, current_type, stream, observe, calls, typedefs):
    from .windows import emit_window
    return emit_window(stage, native, payload, current_symbol, current_type, stream, observe,
                       calls, typedefs, convolution_call=affine_call)


def convolution_function(stage):
    """The function that runs the arithmetic of a constant-matrix stage."""
    schedule = stage.get("arithmetic_schedule", {})
    if schedule.get("id") == "interleaved-position-engines":
        return "interleaved_conv"
    return "shared_conv" if schedule.get("reuse_factor", 1) > 1 else "scheduled_affine_conv"


def affine_call(stage, binding, payload, source_symbol, source_type, output_symbol, output_type):
    positions = stage["implementation"]["positions"]
    function = convolution_function(stage)
    arguments = f"{source_type}, {output_type}, {binding['config_symbol']}, {positions}, ravel_matrix_{stage['operation_ids'][0]}"
    if function != "scheduled_affine_conv":
        arguments += f", {stage['arithmetic_schedule']['reuse_factor']}"
    return f"    ravel::{function}<{arguments}>({source_symbol}, {output_symbol});"
