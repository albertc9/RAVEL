"""Constant matrices built from shared pairs of signed digits."""

import random

import pytest

from ravel_hls.analysis.phara import analyze_constant_matrix, evaluate


def build(weights, biases=None, *, modulus=1 << 20, **options):
    return analyze_constant_matrix(
        weight_codes=tuple(tuple(row) for row in weights),
        aligned_bias_codes=tuple(biases or (0,) * len(weights[0])), modulus=modulus, **options)


def adders(analysis):
    return sum(analysis.summary[name] for name in ("add_nodes", "subtract_nodes", "negate_nodes"))


@pytest.mark.parametrize("weights", [
    ((1, 2), (1, 2)),       # the same sum, shifted
    ((1, -4), (-1, 4)),     # the same difference, shifted and negated
    ((5, 0), (0, 5)),       # not shared: different inputs
], ids=["shift", "shift_and_sign", "different_inputs"])
def test_a_pair_that_recurs_at_another_shift_or_sign_is_formed_once(weights):
    analysis = build(weights)
    assert analysis.proof.status == "proven"
    assert adders(analysis) == {(1, 2): 1, (1, -4): 2, (5, 0): 2}[weights[0]]


def test_the_digits_of_one_coefficient_are_shared_with_other_coefficients():
    # 45 = 5 * 9, 5 = 101b: the pair x + 4x serves 5, 10 and both digit pairs of 45 = 101101b.
    analysis = build(((5, 10, 85),))
    assert analysis.proof.status == "proven"
    assert adders(analysis) == 2


def test_equal_outputs_use_one_sum():
    analysis = build(((3, 3, 3), (7, 7, 7)), biases=(5, 5, 5))
    assert analysis.proof.status == "proven"
    assert len(set(analysis.graph.output_ids)) == 1


@pytest.mark.parametrize("seed", range(12))
def test_random_matrices_keep_every_output_code(seed):
    generator = random.Random(seed)
    inputs, outputs, bits = generator.randint(1, 14), generator.randint(1, 9), generator.randint(1, 9)
    limit = (1 << bits) - 1
    weights = [[generator.choice((0, 1)) * generator.randint(-limit - 1, limit) for _ in range(outputs)] for _ in range(inputs)]
    biases = [generator.choice((0, generator.randint(-300, 300))) for _ in range(outputs)]
    modulus = 1 << generator.choice((9, 16, 24))
    analysis = build(weights, biases, modulus=modulus, dsp_product_budget=generator.choice((0, 3)))
    assert analysis.proof.status == "proven"
    for _ in range(5):
        codes = tuple(generator.randint(-512, 511) for _ in range(inputs))
        assert evaluate(analysis.graph, codes) == tuple(
            (sum(code * row[output] for code, row in zip(codes, weights)) + biases[output]) % modulus for output in range(outputs))


def test_two_convolution_rows_share_the_inputs_they_have_in_common():
    analysis = build(((1, 0), (3, 1), (1, 3), (0, 1)), row_offset=2, output_rows=2)
    assert analysis.proof.status == "proven"
    assert len(analysis.graph.output_ids) == 4


def test_the_earlier_construction_stays_available_for_recorded_projects():
    weights = ((3, 6, 7), (5, -5, 10), (1, 2, 4))
    recorded, current = build(weights, policy_version=1), build(weights)
    assert recorded.proof.status == current.proof.status == "proven"
    assert recorded.proof.reference_coefficients == current.proof.reference_coefficients
    assert adders(current) < adders(recorded)


def test_an_unknown_construction_is_refused():
    with pytest.raises(ValueError, match="version 3"):
        build(((1,),), policy_version=3)
