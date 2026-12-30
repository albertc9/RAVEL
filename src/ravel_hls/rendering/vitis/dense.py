"""Lower a selected sequential Dense matrix schedule without making planning choices."""

import numpy as np

from ...analysis.dense_products import SHORT_INPUT_BITS, dense_steps, product_constants, weight_codes
from ...analysis.ranges import CodeRange
from ...exceptions import ProjectGenerationError
from ...packing import pack_fixed_point_words


HEADER = "firmware/nnet_utils/ravel_dense.h"

PROLOGUE = r'''#ifndef RAVEL_DENSE_H_
#define RAVEL_DENSE_H_
#include "ap_int.h"
#include "hls_stream.h"
#include "nnet_mult.h"
namespace ravel {
'''

EPILOGUE = r'''}
#endif
'''

ENGINE = r'''// One input group meets OUT_LANES outputs per step. The products of a step are
// reduced outside the accumulator loop, so the loop carries one addition. The
// native Dense adds the same products one by one in a wrapping accumulator,
// which gives the same codes.
template<class IN, class OUT, class CONFIG, unsigned MAC_LANES, unsigned OUT_LANES, unsigned WEIGHT_BITS, unsigned STEPS>
void dense_matrix_stream(hls::stream<IN>& input, hls::stream<OUT>& output,
                         const ap_uint<MAC_LANES * WEIGHT_BITS> packed_weights[OUT_LANES][STEPS],
                         typename CONFIG::bias_t biases[CONFIG::n_out]) {
    typedef typename IN::value_type scalar;
    typedef typename OUT::value_type result;
    static_assert(OUT::size == CONFIG::n_out, "Dense matrix output word must hold every output");
    static_assert(CONFIG::n_in % IN::size == 0, "Dense matrix input packing mismatch");
    static_assert(IN::size % MAC_LANES == 0, "Dense matrix lanes must divide the input word");
    static_assert(CONFIG::n_out % OUT_LANES == 0, "Dense matrix output lanes must divide the outputs");
    constexpr unsigned GROUPS = IN::size / MAC_LANES;
    constexpr unsigned PHASES = CONFIG::n_out / OUT_LANES;
    static_assert(STEPS == CONFIG::n_in / MAC_LANES * PHASES, "Dense matrix depth mismatch");
    typename CONFIG::accum_t accumulators[CONFIG::n_out];
    #pragma HLS ARRAY_PARTITION variable=accumulators complete
    #pragma HLS ARRAY_PARTITION variable=biases complete
    for (unsigned unit = 0; unit < CONFIG::n_out; ++unit) {
        #pragma HLS UNROLL
        accumulators[unit] = (typename CONFIG::accum_t)biases[unit];
    }
    IN input_word;
    unsigned group = 0, phase = 0;
DenseMatrix:
    for (unsigned step = 0; step < STEPS; ++step) {
        #pragma HLS PIPELINE II=1
        if (group == 0 && phase == 0) input_word = input.read();
        for (unsigned out = 0; out < OUT_LANES; ++out) {
            #pragma HLS UNROLL
            const ap_uint<MAC_LANES * WEIGHT_BITS> packed = packed_weights[out][step];
            typename CONFIG::accum_t products[MAC_LANES];
            #pragma HLS ARRAY_PARTITION variable=products complete
            #pragma HLS BIND_OP variable=products op=mul impl=dsp
            for (unsigned lane = 0; lane < MAC_LANES; ++lane) {
                #pragma HLS UNROLL
                typename CONFIG::weight_t weight = 0;
                weight.range(WEIGHT_BITS - 1, 0) = packed.range((lane + 1) * WEIGHT_BITS - 1, lane * WEIGHT_BITS);
                products[lane] = (typename CONFIG::accum_t)CONFIG::template product<
                    scalar, typename CONFIG::weight_t>::product(input_word[group * MAC_LANES + lane], weight);
            }
            typename CONFIG::accum_t partial = 0;
            for (unsigned lane = 0; lane < MAC_LANES; ++lane) {
                #pragma HLS UNROLL
                partial += products[lane];
            }
            accumulators[phase * OUT_LANES + out] += partial;
        }
        if (phase + 1 == PHASES) {
            phase = 0;
            group = group + 1 == GROUPS ? 0 : group + 1;
        } else {
            ++phase;
        }
    }
    OUT outgoing;
    for (unsigned unit = 0; unit < CONFIG::n_out; ++unit) {
        #pragma HLS UNROLL
        outgoing[unit] = nnet::cast<scalar, result, CONFIG>(accumulators[unit]);
    }
    output.write(outgoing);
}
'''

SHARED_ENGINE = r'''// Two outputs of a step meet the same input values, so one multiplier forms
// both products of an input value: (high * 2^FIELD + low) * x. FIELD is the
// signed width of one product, so the low field is low * x exactly, and
// high * x is the remaining field plus the sign bit of the low field. Each
// product then takes the unchanged product type and accumulator cast.
// X_BITS and W_BITS are the signed widths of the input and weight codes.
template<class IN, class OUT, class CONFIG, unsigned MAC_LANES, unsigned OUT_LANES, unsigned WEIGHT_BITS, unsigned STEPS,
         unsigned X_BITS, unsigned W_BITS>
void dense_matrix_shared_stream(hls::stream<IN>& input, hls::stream<OUT>& output,
                                const ap_uint<MAC_LANES * WEIGHT_BITS> packed_weights[OUT_LANES][STEPS],
                                typename CONFIG::bias_t biases[CONFIG::n_out]) {
    typedef typename IN::value_type scalar;
    typedef typename OUT::value_type result;
    typedef typename CONFIG::weight_t weight_t;
    typedef decltype(CONFIG::template product<scalar, weight_t>::product(scalar(), weight_t())) product_t;
    static_assert(OUT::size == CONFIG::n_out, "Dense matrix output word must hold every output");
    static_assert(CONFIG::n_in % IN::size == 0, "Dense matrix input packing mismatch");
    static_assert(IN::size % MAC_LANES == 0, "Dense matrix lanes must divide the input word");
    static_assert(CONFIG::n_out % OUT_LANES == 0, "Dense matrix output lanes must divide the outputs");
    static_assert(OUT_LANES % 2 == 0, "Shared multipliers need the outputs of a step in pairs");
    constexpr unsigned GROUPS = IN::size / MAC_LANES;
    constexpr unsigned PHASES = CONFIG::n_out / OUT_LANES;
    constexpr unsigned FIELD = X_BITS + W_BITS;
    constexpr unsigned OPERAND = FIELD + W_BITS + 1;
    constexpr unsigned X_WIDTH = scalar::width;
    constexpr unsigned PRODUCT = product_t::width;
    static_assert(PRODUCT <= FIELD, "Shared multiplier field must hold one product");
    static_assert(STEPS == CONFIG::n_in / MAC_LANES * PHASES, "Dense matrix depth mismatch");
    typename CONFIG::accum_t accumulators[CONFIG::n_out];
    #pragma HLS ARRAY_PARTITION variable=accumulators complete
    #pragma HLS ARRAY_PARTITION variable=biases complete
    for (unsigned unit = 0; unit < CONFIG::n_out; ++unit) {
        #pragma HLS UNROLL
        accumulators[unit] = (typename CONFIG::accum_t)biases[unit];
    }
    IN input_word;
    unsigned group = 0, phase = 0;
DenseMatrix:
    for (unsigned step = 0; step < STEPS; ++step) {
        #pragma HLS PIPELINE II=1
        if (group == 0 && phase == 0) input_word = input.read();
        for (unsigned pair = 0; pair < OUT_LANES / 2; ++pair) {
            #pragma HLS UNROLL
            const ap_uint<MAC_LANES * WEIGHT_BITS> low_word = packed_weights[2 * pair][step];
            const ap_uint<MAC_LANES * WEIGHT_BITS> high_word = packed_weights[2 * pair + 1][step];
            ap_int<OPERAND + X_BITS> wide[MAC_LANES];
            #pragma HLS ARRAY_PARTITION variable=wide complete
            #pragma HLS BIND_OP variable=wide op=mul impl=dsp
            typename CONFIG::accum_t low_products[MAC_LANES], high_products[MAC_LANES];
            #pragma HLS ARRAY_PARTITION variable=low_products complete
            #pragma HLS ARRAY_PARTITION variable=high_products complete
            for (unsigned lane = 0; lane < MAC_LANES; ++lane) {
                #pragma HLS UNROLL
                const scalar value = input_word[group * MAC_LANES + lane];
                const ap_uint<X_WIDTH> value_bits = value.range(X_WIDTH - 1, 0);
                const ap_uint<WEIGHT_BITS> low_bits = low_word.range((lane + 1) * WEIGHT_BITS - 1, lane * WEIGHT_BITS);
                const ap_uint<WEIGHT_BITS> high_bits = high_word.range((lane + 1) * WEIGHT_BITS - 1, lane * WEIGHT_BITS);
                const ap_int<X_BITS> x = value_bits;
                const ap_int<W_BITS> low_weight = low_bits;
                const ap_int<W_BITS> high_weight = high_bits;
                const ap_int<OPERAND> operand = (((ap_int<OPERAND>)high_weight) << FIELD) + low_weight;
                wide[lane] = operand * x;
                const ap_uint<FIELD> low_field = wide[lane].range(FIELD - 1, 0);
                const ap_int<FIELD> low = low_field;
                const ap_int<FIELD> high = (wide[lane] >> FIELD) + wide[lane][FIELD - 1];
                product_t low_product = 0, high_product = 0;
                low_product.range(PRODUCT - 1, 0) = low.range(PRODUCT - 1, 0);
                high_product.range(PRODUCT - 1, 0) = high.range(PRODUCT - 1, 0);
                low_products[lane] = (typename CONFIG::accum_t)low_product;
                high_products[lane] = (typename CONFIG::accum_t)high_product;
            }
            typename CONFIG::accum_t low_partial = 0, high_partial = 0;
            for (unsigned lane = 0; lane < MAC_LANES; ++lane) {
                #pragma HLS UNROLL
                low_partial += low_products[lane];
                high_partial += high_products[lane];
            }
            accumulators[phase * OUT_LANES + 2 * pair] += low_partial;
            accumulators[phase * OUT_LANES + 2 * pair + 1] += high_partial;
        }
        if (phase + 1 == PHASES) {
            phase = 0;
            group = group + 1 == GROUPS ? 0 : group + 1;
        } else {
            ++phase;
        }
    }
    OUT outgoing;
    for (unsigned unit = 0; unit < CONFIG::n_out; ++unit) {
        #pragma HLS UNROLL
        outgoing[unit] = nnet::cast<scalar, result, CONFIG>(accumulators[unit]);
    }
    output.write(outgoing);
}
'''


# Schedule, input codes and accumulators shared by the forms that know the exact ranges.
EXACT_HELPERS = r'''constexpr unsigned dense_sum_bits(unsigned terms) { return terms < 2 ? 0 : 1 + dense_sum_bits((terms + 1) / 2); }

// Input codes of BITS bits, signed only when a value can be negative.
template<unsigned BITS, bool SIGNED> struct dense_code { typedef ap_uint<BITS> type; };
template<unsigned BITS> struct dense_code<BITS, true> { typedef ap_int<BITS> type; };
'''

_EXACT_ENGINE = r'''
template<class IN, class OUT, class CONFIG, class FORM>
void @NAME@(hls::stream<IN>& input, hls::stream<OUT>& output,
        const ap_uint<FORM::mac_lanes * FORM::weight_bits> packed_weights[FORM::output_lanes][FORM::steps],
        typename CONFIG::bias_t biases[CONFIG::n_out]) {
    constexpr unsigned MAC_LANES = FORM::mac_lanes, OUT_LANES = FORM::output_lanes, STEPS = FORM::steps;
    constexpr unsigned WEIGHT_BITS = FORM::weight_bits, X_BITS = FORM::input_bits, SHIFT = FORM::accumulator_shift;
    typedef typename IN::value_type scalar;
    typedef typename OUT::value_type result;
    typedef typename CONFIG::accum_t accum;
    typedef typename dense_code<FORM::input_bits, FORM::input_signed>::type code;
    static_assert(OUT::size == CONFIG::n_out, "Dense matrix output word must hold every output");
    static_assert(CONFIG::n_in % IN::size == 0, "Dense matrix input packing mismatch");
    static_assert(IN::size % MAC_LANES == 0, "Dense matrix lanes must divide the input word");
    static_assert(CONFIG::n_out % OUT_LANES == 0, "Dense matrix output lanes must divide the outputs");
    constexpr unsigned GROUPS = IN::size / MAC_LANES;
    constexpr unsigned PHASES = CONFIG::n_out / OUT_LANES;
    constexpr unsigned SUM = accum::width;
    static_assert(STEPS == CONFIG::n_in / MAC_LANES * PHASES, "Dense matrix depth mismatch");
@CONSTANTS@
    // The accumulator wraps and keeps every product bit, so its codes add modulo 2**SUM.
    ap_uint<SUM> accumulators[CONFIG::n_out];
    #pragma HLS ARRAY_PARTITION variable=accumulators complete
    #pragma HLS ARRAY_PARTITION variable=biases complete
    for (unsigned unit = 0; unit < CONFIG::n_out; ++unit) {
        #pragma HLS UNROLL
        const accum bias = (accum)biases[unit];
        const ap_uint<SUM> start = bias.range(SUM - 1, 0);
        accumulators[unit] = start@REMOVED@;
    }
    IN input_word;
    unsigned group = 0, phase = 0;
DenseMatrix:
    for (unsigned step = 0; step < STEPS; ++step) {
        #pragma HLS PIPELINE II=1@STYLE@
        if (group == 0 && phase == 0) input_word = input.read();
        code values[MAC_LANES];
        #pragma HLS ARRAY_PARTITION variable=values complete
        for (unsigned lane = 0; lane < MAC_LANES; ++lane) {
            #pragma HLS UNROLL
            const scalar value = input_word[group * MAC_LANES + lane];
            const ap_uint<X_BITS> bits = value.range(X_BITS - 1, 0);
            values[lane] = bits;
        }
@PRODUCTS@
        if (phase + 1 == PHASES) {
            phase = 0;
            group = group + 1 == GROUPS ? 0 : group + 1;
        } else {
            ++phase;
        }
    }
    OUT outgoing;
    for (unsigned unit = 0; unit < CONFIG::n_out; ++unit) {
        #pragma HLS UNROLL
        accum value = 0;
        value.range(SUM - 1, 0) = accumulators[unit];
        outgoing[unit] = nnet::cast<scalar, result, CONFIG>(value);
    }
    output.write(outgoing);
}
'''


def _exact_engine(note, name, *, constants="", removed="", products, style=""):
    text = _EXACT_ENGINE.lstrip("\n")
    for mark, value in (("NAME", name), ("CONSTANTS", constants), ("REMOVED", removed), ("PRODUCTS", products), ("STYLE", style)):
        text = text.replace(f"@{mark}@", value)
    return note + text


PACKED_SUM = r'''// The sum of LANES packed products. The operand of a multiplier is the
// concatenation of PACK weights, stored with the borrow of the field below.
template<class CODE, unsigned X_BITS, unsigned PACK, unsigned WEIGHT_BITS, unsigned SPACING, unsigned LANES>
ap_uint<PACK * SPACING> dense_packed_sum(const CODE values[LANES], const ap_uint<PACK * WEIGHT_BITS> weights[LANES],
                                         const ap_uint<PACK * SPACING> offsets) {
    #pragma HLS INLINE
    constexpr unsigned OPERAND = (PACK - 1) * SPACING + WEIGHT_BITS;
    ap_int<PACK * SPACING + 1> sum = offsets;
    for (unsigned lane = 0; lane < LANES; ++lane) {
        #pragma HLS UNROLL
        ap_int<OPERAND> operand = 0;
        for (unsigned field = 0; field < PACK; ++field) {
            #pragma HLS UNROLL
            const ap_uint<WEIGHT_BITS> bits = weights[lane].range((field + 1) * WEIGHT_BITS - 1, field * WEIGHT_BITS);
            const ap_int<WEIGHT_BITS> weight = bits;
            const ap_int<SPACING> extended = weight;
            const unsigned top = field + 1 == PACK ? OPERAND : (field + 1) * SPACING;
            operand.range(top - 1, field * SPACING) = extended.range(top - 1 - field * SPACING, 0);
        }
        const ap_int<OPERAND + X_BITS + 1> product = operand * values[lane];
        #pragma HLS BIND_OP variable=product op=mul impl=dsp
        sum += product;
    }
    return sum.range(PACK * SPACING - 1, 0);
}

'''

SEPARATE_SUM = r'''// HLS moves a multiplier with a short input to logic against its binding,
// unless the sum of two is a function of its own. In a free-running pipeline
// such a function needs no logic to hold its result.
template<class CODE, unsigned X_BITS, unsigned PACK, unsigned WEIGHT_BITS, unsigned SPACING, unsigned LANES>
ap_uint<PACK * SPACING> dense_separate_sum(const CODE values[LANES], const ap_uint<PACK * WEIGHT_BITS> weights[LANES],
                                           const ap_uint<PACK * SPACING> offsets) {
    #pragma HLS INLINE off
    #pragma HLS PIPELINE II=1
    #pragma HLS ARRAY_PARTITION variable=values complete
    #pragma HLS ARRAY_PARTITION variable=weights complete
    return dense_packed_sum<CODE, X_BITS, PACK, WEIGHT_BITS, SPACING, LANES>(values, weights, offsets);
}

'''


def _packed_engine(name, sum_function, *, note="", style=""):
    return _exact_engine(note + r'''// One input group meets OUT_LANES outputs per step; PACK of them share a
// multiplier. An offset keeps every field non-negative, so splitting is wiring.
''', name, style=style,
    constants="""    constexpr unsigned PACK = FORM::products_per_multiplier, FIELD = FORM::field_bits, SPACING = FORM::spacing_bits;
    constexpr unsigned LANES = FORM::summed_lanes, BLOCKS = MAC_LANES / LANES;
    static_assert(MAC_LANES % LANES == 0 && OUT_LANES % PACK == 0, "Packed lanes must divide the group and the outputs");
    ap_uint<PACK * SPACING> offsets = 0;
    for (unsigned field = 0; field < PACK; ++field) {
        #pragma HLS UNROLL
        offsets.range((field + 1) * SPACING - 1, field * SPACING) = (ap_uint<SPACING>)FORM::offset;
    }""",
    removed=" - (ap_uint<SUM>)(((ap_uint<SUM>)FORM::removed) << SHIFT)",
    products="""        for (unsigned bundle = 0; bundle < OUT_LANES / PACK; ++bundle) {
            #pragma HLS UNROLL
            ap_uint<PACK * SPACING> sums[BLOCKS];
            #pragma HLS ARRAY_PARTITION variable=sums complete
            for (unsigned block = 0; block < BLOCKS; ++block) {
                #pragma HLS UNROLL
                code block_values[LANES];
                ap_uint<PACK * WEIGHT_BITS> block_weights[LANES];
                #pragma HLS ARRAY_PARTITION variable=block_values complete
                #pragma HLS ARRAY_PARTITION variable=block_weights complete
                for (unsigned link = 0; link < LANES; ++link) {
                    #pragma HLS UNROLL
                    const unsigned lane = block * LANES + link;
                    block_values[link] = values[lane];
                    for (unsigned field = 0; field < PACK; ++field) {
                        #pragma HLS UNROLL
                        const ap_uint<MAC_LANES * WEIGHT_BITS> word = packed_weights[bundle * PACK + field][step];
                        block_weights[link].range((field + 1) * WEIGHT_BITS - 1, field * WEIGHT_BITS) =
                            word.range((lane + 1) * WEIGHT_BITS - 1, lane * WEIGHT_BITS);
                    }
                }
                sums[block] = @SUM@<code, X_BITS, PACK, WEIGHT_BITS, SPACING, LANES>(block_values, block_weights, offsets);
            }
            for (unsigned field = 0; field < PACK; ++field) {
                #pragma HLS UNROLL
                ap_uint<FIELD + dense_sum_bits(BLOCKS)> partial = 0;
                for (unsigned block = 0; block < BLOCKS; ++block) {
                    #pragma HLS UNROLL
                    const ap_uint<FIELD> part = sums[block].range(field * SPACING + FIELD - 1, field * SPACING);
                    partial += part;
                }
                accumulators[phase * OUT_LANES + bundle * PACK + field] += ((ap_uint<SUM>)partial) << SHIFT;
            }
        }""".replace("@SUM@", sum_function))


PACKED_ENGINE = _packed_engine("dense_matrix_packed_stream", "dense_packed_sum")
SHORT_ENGINE = _packed_engine("dense_matrix_short_stream", "dense_separate_sum", note=SEPARATE_SUM, style=" style=frp")

LOGIC_ENGINE = _exact_engine(
    "// One input group meets OUT_LANES outputs per step; the products are formed in logic.\n",
    "dense_matrix_logic_stream",
    products="""        for (unsigned out = 0; out < OUT_LANES; ++out) {
            #pragma HLS UNROLL
            const ap_uint<MAC_LANES * WEIGHT_BITS> word = packed_weights[out][step];
            ap_int<X_BITS + WEIGHT_BITS + 1 + dense_sum_bits(MAC_LANES)> partial = 0;
            for (unsigned lane = 0; lane < MAC_LANES; ++lane) {
                #pragma HLS UNROLL
                const ap_uint<WEIGHT_BITS> bits = word.range((lane + 1) * WEIGHT_BITS - 1, lane * WEIGHT_BITS);
                const ap_int<WEIGHT_BITS> weight = bits;
                const ap_int<X_BITS + WEIGHT_BITS + 1> product = weight * values[lane];
                #pragma HLS BIND_OP variable=product op=mul impl=fabric
                partial += product;
            }
            accumulators[phase * OUT_LANES + out] += ((ap_uint<SUM>)(ap_int<SUM>)partial) << SHIFT;
        }""")


ENGINES = {"dense_matrix_stream": ENGINE, "dense_matrix_shared_stream": SHARED_ENGINE,
           "dense_matrix_packed_stream": PACKED_ENGINE, "dense_matrix_short_stream": SHORT_ENGINE,
           "dense_matrix_logic_stream": LOGIC_ENGINE}
_PACKED = {"dense_matrix_packed_stream", "dense_matrix_short_stream"}
_EXACT = _PACKED | {"dense_matrix_logic_stream"}


def engine_of(schedule):
    """The function that implements a recorded schedule."""
    if schedule.get("logic"):
        return "dense_matrix_logic_stream"
    packing = schedule.get("packing")
    if not packing:
        return "dense_matrix_stream"
    if packing["id"] == "shared-input-multiplier":
        return "dense_matrix_shared_stream"
    short = CodeRange(*packing["input_codes"]).bits <= SHORT_INPUT_BITS
    return "dense_matrix_short_stream" if short else "dense_matrix_packed_stream"


def source(schedules):
    """Header text with only the engines the recorded schedules use."""
    used = {engine_of(schedule) for schedule in schedules}
    return (PROLOGUE + (EXACT_HELPERS if used & _EXACT else "") + (PACKED_SUM if used & _PACKED else "")
            + "".join(text for name, text in ENGINES.items() if name in used) + EPILOGUE)


def matrix_words(parameter, schedule):
    """One ROM per output lane; a word holds one input group for the output of that lane and step."""
    if engine_of(schedule) in _EXACT:
        bits = (schedule.get("logic") or schedule["packing"])["weight_bits"]
        codes = product_constants(weight_codes(parameter, schedule["inputs"], schedule["outputs"]), schedule).codes & ((1 << bits) - 1)
        return [[sum(int(code) << (bits * lane) for lane, code in enumerate(word)) for word in codes[:, output]]
                for output in range(schedule["output_lanes"])]
    precision = parameter.numeric_type
    values = np.asarray(parameter.values).reshape(schedule["inputs"], schedule["outputs"])
    steps = dense_steps(values, schedule["mac_lanes"], schedule["output_lanes"])
    if len(steps) != schedule["steps"]:
        raise ProjectGenerationError(f"Dense weight {parameter.symbol} packed depth does not match its schedule")
    try:
        return [pack_fixed_point_words(list(steps[:, output].reshape(-1)), width=precision["width"],
                                       integer=precision["integer"], signed=precision["signed"],
                                       lanes=schedule["mac_lanes"])
                for output in range(schedule["output_lanes"])]
    except ValueError as error:
        raise ProjectGenerationError(f"Dense weight {parameter.symbol} cannot be packed: {error}") from error


def weights_path(parameter):
    return f"firmware/weights/{parameter.symbol}_ravel_matrix.h"


def weights_header(parameter, schedule):
    roms = matrix_words(parameter, schedule)
    form = (schedule.get("logic") or schedule["packing"]) if engine_of(schedule) in _EXACT else None
    bits = schedule["mac_lanes"] * (form["weight_bits"] if form else parameter.numeric_type["width"])
    digits = (bits + 3) // 4
    name = f"{parameter.symbol}_ravel_matrix"
    guard = f"RAVEL_{parameter.symbol.upper()}_MATRIX_H_"
    lines = [f"#ifndef {guard}", f"#define {guard}", "", '#include "ap_int.h"', "",
             f"const ap_uint<{bits}> {name}[{len(roms)}][{schedule['steps']}] = {{"]
    for lane, words in enumerate(roms):
        lines.append("    {")
        lines += [f'        ap_uint<{bits}>("0x{word:0{digits}x}", 16)' + ("," if index + 1 < len(words) else "")
                  for index, word in enumerate(words)]
        lines.append("    }" + ("," if lane + 1 < len(roms) else ""))
    lines += ["};", ""]
    if form:
        lines += [*_form_struct(name, parameter, schedule, form), ""]
    lines += ["#endif", ""]
    return "\n".join(lines)


def _form_struct(name, parameter, schedule, form):
    """The constants of an exact form. One type keeps the name of the function short enough for the HLS reports."""
    values = CodeRange(*form["input_codes"])
    constants = {**{key: schedule[key] for key in ("mac_lanes", "output_lanes", "steps")},
                 "weight_bits": form["weight_bits"], "input_bits": values.bits, "accumulator_shift": form["accumulator_shift"],
                 **{key: form[key] for key in ("products_per_multiplier", "summed_lanes", "field_bits", "spacing_bits") if key in form}}
    lines = [f"struct {name}_form {{", f"    static constexpr bool input_signed = {str(values.signed).lower()};",
             *(f"    static constexpr unsigned {key} = {value};" for key, value in constants.items())]
    if "field_bits" in form:
        weights = product_constants(weight_codes(parameter, schedule["inputs"], schedule["outputs"]), schedule)
        lines += [f"    static constexpr unsigned long long offset = {weights.offset}ULL;",
                  f"    static constexpr unsigned long long removed = {weights.removed}ULL;"]
    return [*lines, "};"]


def emit_matrix(stage, native, payload, current_symbol, current_type, stream):
    """Return the call of one Dense matrix stage and its output stream."""
    operation = stage["operation_ids"][0]
    binding = native[operation]
    schedule = stage["dense"]
    weight, bias = payload[f"{operation}:weight"], payload[f"{operation}:bias"]
    stream(binding["output_type"], binding["output_symbol"])
    engine = engine_of(schedule)
    arguments = f"{current_type}, {binding['output_type']}, {binding['config_symbol']}, "
    if engine in _EXACT:
        arguments += f"{weight.symbol}_ravel_matrix_form"
    else:
        arguments += (f"{schedule['mac_lanes']}, {schedule['output_lanes']}, {weight.numeric_type['width']}, "
                      f"{schedule['steps']}")
        if schedule.get("packing"):
            # The field is the sum of the signed operand widths; the weight's follows from its recorded type.
            weight_bits = weight.numeric_type["width"] + (0 if weight.numeric_type["signed"] else 1)
            arguments += f", {schedule['packing']['field_bits'] - weight_bits}, {weight_bits}"
    call = (f"    ravel::{engine}<{arguments}>({current_symbol}, {binding['output_symbol']}, "
            f"{weight.symbol}_ravel_matrix, {bias.symbol});")
    return call, binding["output_symbol"], binding["output_type"]
