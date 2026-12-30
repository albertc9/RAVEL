"""Lower an explicit captured-window schedule without making planning choices."""

SOURCE = r'''#ifndef RAVEL_WINDOWS_H_
#define RAVEL_WINDOWS_H_
#include "hls_stream.h"
#include "nnet_mult.h"
namespace ravel {
// What a convolution writes: its own type, unless its stage finishes the
// values of the following operations here and specializes this type.
template<class CONFIG, class RESULT> struct convolution_output {
    typedef RESULT type;
    static RESULT finish(type value) {
        #pragma HLS INLINE
        return value;
    }
};
template<class IN, class OUT, class CONFIG, unsigned POSITIONS>
void scheduled_conv(hls::stream<IN>& input, hls::stream<OUT>& output,
                    typename CONFIG::weight_t weights[CONFIG::filt_height * CONFIG::n_chan * CONFIG::n_filt],
                    typename CONFIG::bias_t biases[CONFIG::n_filt]) {
    typedef typename IN::value_type scalar;
    typedef convolution_output<CONFIG, typename OUT::value_type> written;
    typedef typename CONFIG::mult_config MULT;
    static_assert(CONFIG::filt_width == 1 && CONFIG::stride_width == 1, "Temporal windows required");
    static_assert(CONFIG::in_width % POSITIONS == 0, "Positions must divide the row");
    static_assert(IN::size == POSITIONS * CONFIG::n_chan, "Input lane contract");
    static_assert(OUT::size == POSITIONS * CONFIG::n_filt, "Output lane contract");
    // Each row slot belongs to one spatial position. Arithmetic reads a local
    // snapshot; history receives only the next input, never an arithmetic result.
    static scalar history[CONFIG::filt_height][CONFIG::in_width][CONFIG::n_chan];
    #pragma HLS ARRAY_PARTITION variable=history complete dim=0
    #pragma HLS ARRAY_PARTITION variable=weights complete
    #pragma HLS ARRAY_PARTITION variable=biases complete
WindowWords:
    for (unsigned word = 0; word < CONFIG::in_height * CONFIG::in_width / POSITIONS; ++word) {
        #pragma HLS PIPELINE II=1
        const unsigned row = word / (CONFIG::in_width / POSITIONS);
        const unsigned column = (word % (CONFIG::in_width / POSITIONS)) * POSITIONS;
        IN incoming = input.read();
        scalar window[POSITIONS][CONFIG::filt_height * CONFIG::n_chan];
        #pragma HLS ARRAY_PARTITION variable=window complete dim=0
        for (unsigned position = 0; position < POSITIONS; ++position) {
            #pragma HLS UNROLL
            for (unsigned tap = 0; tap < CONFIG::filt_height; ++tap) {
                #pragma HLS UNROLL
                for (unsigned channel = 0; channel < CONFIG::n_chan; ++channel) {
                    #pragma HLS UNROLL
                    window[position][tap * CONFIG::n_chan + channel] =
                        tap + 1 == CONFIG::filt_height ? incoming[position * CONFIG::n_chan + channel]
                        : history[tap + 1][column + position][channel];
                    history[tap][column + position][channel] = window[position][tap * CONFIG::n_chan + channel];
                }
            }
        }
        if (row + 1 >= CONFIG::filt_height && (row + 1 - CONFIG::filt_height) % CONFIG::stride_height == 0) {
            OUT outgoing;
            #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
            for (unsigned position = 0; position < POSITIONS; ++position) {
                #pragma HLS UNROLL
                typename MULT::accum_t products[MULT::n_in][MULT::n_out];
                typename MULT::accum_t sums[MULT::n_out];
                #pragma HLS ARRAY_PARTITION variable=products complete dim=0
                #pragma HLS ARRAY_PARTITION variable=sums complete dim=0
                for (unsigned i = 0; i < MULT::n_in; ++i) {
                    #pragma HLS UNROLL
                    for (unsigned f = 0; f < MULT::n_out; ++f) {
                        #pragma HLS UNROLL
                        products[i][f] = MULT::template product<scalar, typename MULT::weight_t>::product(window[position][i], weights[i * MULT::n_out + f]);
                    }
                }
                for (unsigned f = 0; f < MULT::n_out; ++f) {
                    #pragma HLS UNROLL
                    sums[f] = (typename MULT::accum_t)biases[f];
                }
                // Preserve native dense_latency's per-product cast and ordered
                // fixed-point accumulation, including wrap and rounding modes.
                for (unsigned i = 0; i < MULT::n_in; ++i) {
                    #pragma HLS UNROLL
                    for (unsigned f = 0; f < MULT::n_out; ++f) {
                        #pragma HLS UNROLL
                        sums[f] += products[i][f];
                    }
                }
                for (unsigned f = 0; f < MULT::n_out; ++f) {
                    #pragma HLS UNROLL
                    outgoing[position * CONFIG::n_filt + f] = written::finish(nnet::cast<scalar, typename written::type, MULT>(sums[f]));
                }
            }
            output.write(outgoing);
        }
    }
}

template<class IN, class OUT, class CONFIG, unsigned POSITIONS>
void scheduled_pool(hls::stream<IN>& input, hls::stream<OUT>& output) {
    static_assert(CONFIG::pool_height == CONFIG::stride_height && CONFIG::pool_width == 1, "Nonoverlapping temporal pool required");
    static_assert(IN::size == POSITIONS * CONFIG::n_filt && OUT::size == IN::size, "Pool lane contract");
    typename CONFIG::accum_t maxima[CONFIG::in_width][CONFIG::n_filt];
    #pragma HLS ARRAY_PARTITION variable=maxima complete dim=0
PoolWords:
    for (unsigned word = 0; word < CONFIG::in_height * CONFIG::in_width / POSITIONS; ++word) {
        #pragma HLS PIPELINE II=1
        const unsigned row = word / (CONFIG::in_width / POSITIONS);
        const unsigned column = (word % (CONFIG::in_width / POSITIONS)) * POSITIONS;
        IN incoming = input.read();
        OUT outgoing;
        #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
        for (unsigned position = 0; position < POSITIONS; ++position) {
            #pragma HLS UNROLL
            for (unsigned f = 0; f < CONFIG::n_filt; ++f) {
                #pragma HLS UNROLL
                // hls4ml max-pool compares values after the pool accumulator cast.
                typename CONFIG::accum_t value = incoming[position * CONFIG::n_filt + f];
                if (row % CONFIG::pool_height == 0 || value > maxima[column + position][f])
                    maxima[column + position][f] = value;
                outgoing[position * CONFIG::n_filt + f] = maxima[column + position][f];
            }
        }
        if ((row + 1) % CONFIG::pool_height == 0) output.write(outgoing);
    }
}

// The same pool over values that already have the type it writes.
template<class WORD, class CONFIG, unsigned POSITIONS>
void finished_pool(hls::stream<WORD>& input, hls::stream<WORD>& output) {
    static_assert(CONFIG::pool_height == CONFIG::stride_height && CONFIG::pool_width == 1, "Nonoverlapping temporal pool required");
    static_assert(WORD::size == POSITIONS * CONFIG::n_filt, "Pool lane contract");
    typename WORD::value_type maxima[CONFIG::in_width][CONFIG::n_filt];
    #pragma HLS ARRAY_PARTITION variable=maxima complete dim=0
PoolWords:
    for (unsigned word = 0; word < CONFIG::in_height * CONFIG::in_width / POSITIONS; ++word) {
        #pragma HLS PIPELINE II=1
        const unsigned row = word / (CONFIG::in_width / POSITIONS);
        const unsigned column = (word % (CONFIG::in_width / POSITIONS)) * POSITIONS;
        WORD incoming = input.read();
        WORD outgoing;
        #pragma HLS ARRAY_PARTITION variable=outgoing complete dim=0
        for (unsigned position = 0; position < POSITIONS; ++position) {
            #pragma HLS UNROLL
            for (unsigned f = 0; f < CONFIG::n_filt; ++f) {
                #pragma HLS UNROLL
                const typename WORD::value_type value = incoming[position * CONFIG::n_filt + f];
                if (row % CONFIG::pool_height == 0 || value > maxima[column + position][f])
                    maxima[column + position][f] = value;
                outgoing[position * CONFIG::n_filt + f] = maxima[column + position][f];
            }
        }
        if ((row + 1) % CONFIG::pool_height == 0) output.write(outgoing);
    }
}
}
#endif
'''


def _kind(operation):
    return operation.rsplit("_", 1)[0]


def finished_operations(stage):
    """The operations whose values the convolution of a stage already writes."""
    return tuple(stage.get("finish", {}).get("operations", ()))


def emit_window(stage, native, payload, current_symbol, current_type, stream, observe, calls, typedefs, *, convolution_call=None):
    positions = stage["implementation"]["positions"]
    finished = finished_operations(stage)
    convolution = stage["operation_ids"][0]
    final = stage["operation_ids"][-1]
    for operation in stage["operation_ids"]:
        kind = _kind(operation)
        if operation in finished and kind != "max_pool2d":
            continue
        binding = native[operation]
        config = binding["config_symbol"]
        # The convolution writes the type and the values of the last operation it finishes.
        written = finished[-1] if operation == convolution and finished else operation
        output_type = f"ravel_{written}_window_t"
        output_symbol = native[written if _kind(written) != "max_pool2d" else operation]["output_symbol"]
        if operation == convolution or operation not in finished:
            typedefs.append(f"typedef nnet::array<{native[written]['output_precision_cpp']}, {stage['output']['lanes']}> {output_type};")
        stream(output_type, output_symbol)
        if operation == convolution:
            calls.append(convolution_call(stage, binding, payload, current_symbol, current_type, output_symbol, output_type)
                         if convolution_call else
                         f"    ravel::scheduled_conv<{current_type}, {output_type}, {config}, {positions}>({current_symbol}, "
                         f"{output_symbol}, {payload[f'{operation}:weight'].symbol}, {payload[f'{operation}:bias'].symbol});")
        elif operation in finished:
            calls.append(f"    ravel::finished_pool<{output_type}, {config}, {positions}>({current_symbol}, {output_symbol});")
        elif kind == "relu":
            calls.append(f"    nnet::relu<{current_type}, {output_type}, {config.replace('config', 'relu_config')}>({current_symbol}, {output_symbol});")
        else:
            calls.append(f"    ravel::scheduled_pool<{current_type}, {output_type}, {config}, {positions}>({current_symbol}, {output_symbol});")
        # Values finished for the pool are no output of an operation of the model.
        if operation != final and written != final and _kind(written) != "max_pool2d":
            observe(f"{written}:out0", output_symbol, native[written]["output_shape"])
        current_symbol, current_type = output_symbol, output_type
    return current_symbol, current_type


def finish_struct(stage, native):
    """The type a convolution computes and the operations it applies before the stream."""
    finished = finished_operations(stage)
    if not finished:
        return ""
    convolution, activation = native[stage["operation_ids"][0]], native[finished[0]]
    result = native[finished[-1]]["output_precision_cpp"]
    compared = f"        {native[finished[-1]]['config_symbol']}::accum_t compared = rectified;\n" if len(finished) > 1 else ""
    return (f"namespace ravel {{\ntemplate<> struct convolution_output<{convolution['config_symbol']}, {result}> {{\n"
            f"    typedef {convolution['output_precision_cpp']} type;\n"
            f"    static {result} finish(type value) {{\n        #pragma HLS INLINE\n"
            f"        {activation['output_precision_cpp']} rectified = 0;\n        if (value > 0) rectified = value;\n{compared}"
            f"        return {'compared' if compared else 'rectified'};\n    }}\n}};\n}}\n")


from .affine import emit_affine

LOWERINGS = {"aria-window-stream": emit_window, "aria-affine-window": emit_affine}
