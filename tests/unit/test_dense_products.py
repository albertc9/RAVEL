import numpy as np
import pytest

from ravel_hls.analysis.dense_products import (
    DenseOperands, dense_steps, field_codes, logic_products, pack_products, product_constants,
)
from ravel_hls.analysis.ranges import CodeRange
from ravel_hls.exceptions import CompatibilityError
from ravel_hls.planning.strategies import dense_forms
from ravel_hls.planning.windows import DenseSchedule

PORTS = (27, 18)


def schedule_of(operands, form, mac_lanes, output_lanes):
    return DenseSchedule(*operands.weights.shape, mac_lanes, output_lanes, products_form=form).to_dict()


def multiply_packed(operands, schedule, inputs):
    """The arithmetic of the packed engine on Python integers, with the port widths checked."""
    form = schedule["packing"]
    packed, lanes, width = form["products_per_multiplier"], form["summed_lanes"], form["spacing_bits"]
    used = (1 << form["field_bits"]) - 1
    constants = product_constants(operands.weights, schedule)
    sums = [-constants.removed] * schedule["outputs"]
    offsets = sum(constants.offset << (width * field) for field in range(packed))
    phases = schedule["outputs"] // schedule["output_lanes"]
    for step, words in enumerate(constants.codes):
        group, phase = divmod(step, phases)
        values = inputs[group * schedule["mac_lanes"]:(group + 1) * schedule["mac_lanes"]]
        for bundle in range(0, schedule["output_lanes"], packed):
            fields = words[bundle:bundle + packed]
            for block in range(0, schedule["mac_lanes"], lanes):
                total = offsets
                for lane in range(block, block + lanes):
                    operand = 0
                    for field, codes in enumerate(fields):
                        top = (packed - 1) * width + form["weight_bits"] if field == packed - 1 else (field + 1) * width
                        operand |= (int(codes[lane]) & ((1 << (top - field * width)) - 1)) << (field * width)
                    operand_bits = (packed - 1) * width + form["weight_bits"]
                    if operand >> (operand_bits - 1):
                        operand -= 1 << operand_bits
                    assert operand_bits <= PORTS[0]
                    total += operand * int(values[lane])
                assert abs(total) < 1 << 47
                for field in range(len(fields)):
                    sums[phase * schedule["output_lanes"] + bundle + field] += (total >> (field * width)) & used
    return sums


@pytest.mark.parametrize("weight_bits,values", [
    (3, CodeRange(0, 7)), (4, CodeRange(0, 7)), (3, CodeRange(-16, 15)), (7, CodeRange(0, 1023)),
    (4, CodeRange(0, 3)), (8, CodeRange(-512, 511)), (5, CodeRange(0, 31)),
])
@pytest.mark.parametrize("mac_lanes,output_lanes", [(8, 8), (4, 2), (3, 6), (8, 1)])
def test_packed_products_equal_the_matrix_product(weight_bits, values, mac_lanes, output_lanes):
    generator = np.random.default_rng(weight_bits * 100 + mac_lanes)
    limit = 1 << (weight_bits - 1)
    weights = generator.integers(-limit, limit, size=(24, 12 if output_lanes % 4 else 16))
    operands = DenseOperands(weights, values, 0)
    form = pack_products(operands, mac_lanes, output_lanes, PORTS)
    if form is None:
        assert values.bits <= 4 and (values.signed or mac_lanes % 2)
        return
    schedule = schedule_of(operands, form, mac_lanes, output_lanes)

    extremes = [np.where(weights[:, 0] > 0, values.high, values.low), np.where(weights[:, 0] > 0, values.low, values.high)]
    for inputs in (*extremes, *generator.integers(values.low, values.high + 1, size=(20, 24))):
        assert multiply_packed(operands, schedule, inputs) == (inputs @ weights).tolist()


def test_narrow_operands_put_more_products_in_one_multiplier():
    generator = np.random.default_rng(3)
    narrow = DenseOperands(generator.integers(-4, 4, size=(896, 32)), CodeRange(0, 7), 0)
    wide = DenseOperands(generator.integers(-64, 64, size=(960, 32)), CodeRange(0, 1023), 0)

    packed, shared = (pack_products(operands, 64, 8, PORTS) for operands in (narrow, wide))

    assert (packed.products_per_multiplier, packed.summed_lanes, packed.multipliers(64, 8)) == (4, 2, 128)
    assert (shared.products_per_multiplier, shared.summed_lanes, shared.multipliers(64, 8)) == (2, 2, 256)


@pytest.mark.parametrize("input_bits", range(1, 11))
@pytest.mark.parametrize("weight_bits", range(2, 8))
def test_short_inputs_are_packed_only_as_sums_that_synthesis_binds(input_bits, weight_bits):
    limit = 1 << (weight_bits - 1)
    weights = np.random.default_rng(weight_bits).integers(-limit, limit, size=(64, 16))
    form = pack_products(DenseOperands(weights, CodeRange(0, (1 << input_bits) - 1), 0), 16, 8, PORTS)
    if form is None:
        assert input_bits < 3
    elif input_bits <= 4:
        assert form.summed_lanes == 2 and input_bits + form.weight_bits >= 6


@pytest.mark.parametrize("values,weight_bits,expected", [
    (CodeRange(0, 1), 7, ["logic"]), (CodeRange(0, 3), 2, ["logic"]), (CodeRange(0, 3), 5, ["packed"]),
    (CodeRange(0, 7), 2, ["packed", "logic"]), (CodeRange(0, 255), 7, ["packed"]),
    (CodeRange(-8, 7), 5, ["logic"]), (CodeRange(-16, 15), 5, ["packed"]),
])
def test_every_offered_form_is_one_that_synthesis_builds(values, weight_bits, expected):
    limit = 1 << (weight_bits - 1)
    weights = np.random.default_rng(5).integers(-limit, limit, size=(64, 16))
    operands = DenseOperands(weights, values, 0)
    assert [schedule.form for schedule in dense_forms(DenseSchedule(64, 16, 16, 8), operands, PORTS)] == expected


def test_an_input_wider_than_the_port_is_not_packed():
    operands = DenseOperands(np.ones((8, 4), dtype=np.int64), CodeRange(0, (1 << 18) - 1), 0)
    assert pack_products(operands, 4, 4, PORTS) is None


def test_other_weights_keep_a_recorded_form_only_inside_its_ranges():
    generator = np.random.default_rng(9)
    weights = generator.integers(-4, 4, size=(64, 8))
    operands = DenseOperands(weights, CodeRange(0, 7), 0)
    for form in (pack_products(operands, 8, 8, PORTS), logic_products(operands)):
        schedule = schedule_of(operands, form, 8, 8)
        product_constants(np.roll(weights, 8, axis=0), schedule)
        with pytest.raises(CompatibilityError, match="ordinary conversion"):
            product_constants(weights * 8, schedule)


def test_field_codes_reconstruct_the_packed_operand():
    weights = np.random.default_rng(1).integers(-4, 4, size=(16, 8))
    steps = dense_steps(weights, 4, 8)
    codes = field_codes(steps, 4)
    operand = lambda values: sum(values[:, field] << (6 * field) for field in range(4))
    concatenated = sum((codes[:, field] & 63) << (6 * field) for field in range(4))
    assert np.array_equal(concatenated & ((1 << 24) - 1), operand(steps[:, :4]) & ((1 << 24) - 1))
