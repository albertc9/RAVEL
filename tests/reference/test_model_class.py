"""Models of the supported topology with varied quantizer forms and widths."""

import numpy as np
import pytest

from ravel_hls import analyze, convert
from ravel_hls.exceptions import CompatibilityError


KU5P = {"Part": "xcku5p-ffvb676-2-e", "ClockPeriod": 5}
VERIFIED = {"Verification": {"Mode": "required", "Samples": 8}}


def quantizer(place, *, form="kif", overflow="SAT_SYM", rounding="RND", integer=None, fraction=None, per_element=False, signed=True):
    """An HGQ2 quantizer; `per_element` learns one width per element instead of one per tensor."""
    from hgq.config import QuantizerConfig

    integer = (3 if place == "datalane" else 0) if integer is None else integer
    fraction = (5 if place == "datalane" else 6) if fraction is None else fraction
    axes = {"homogeneous_axis": (0,) if place == "datalane" else (), "heterogeneous_axis": None} if per_element else {
        "homogeneous_axis": None, "heterogeneous_axis": ()}
    width = {"i0": integer, "f0": fraction} if form == "kif" else {"i0": integer, "b0": integer + fraction}
    return QuantizerConfig(form, place, overflow_mode=overflow, round_mode=rounding, k0=signed, **axes, **width)


def make_model(*, blocks=2, hidden=(4,), inputs=None, first=None, weights=None, biases=None, outputs=None, height=64, spread=False):
    """Build a chain of one or two pooled groups, the second one separable, with a Dense head.

    `outputs` maps a layer name to its output quantizer. `spread` gives the
    elements of the per-element quantizers different widths.
    """
    import keras
    from hgq.layers import QConv2D, QDense

    keras.utils.set_random_seed(1829)
    outputs = outputs or {}

    def layer(kind, name, *arguments, **settings):
        source = first if name == "conv_0" and first is not None else inputs
        output = {"enable_oq": True, "oq_conf": outputs[name]} if name in outputs else {}
        return kind(*arguments, name=name, iq_conf=source or quantizer("datalane"), kq_conf=weights or quantizer("weight"),
                    bq_conf=biases or quantizer("bias"), **output, **settings)

    value = tensor = keras.Input((height, 4, 1))
    value = layer(QConv2D, "conv_0", 4, (7, 1), strides=(2, 1), activation="relu")(value)
    value = keras.layers.MaxPool2D((2, 1))(value)
    if blocks == 2:
        value = layer(QConv2D, "conv_1", 4, (3, 1))(value)
        value = layer(QConv2D, "conv_2", 4, (1, 1), activation="relu")(value)
        value = keras.layers.MaxPool2D((2, 1))(value)
    value = keras.layers.Flatten()(value)
    for index, units in enumerate(hidden):
        value = keras.layers.ReLU()(layer(QDense, f"hidden_{index}", units)(value))
    model = keras.Model(tensor, layer(QDense, "score", 1)(value))
    generator = np.random.default_rng(1829)
    for item in model.layers:
        if getattr(item, "bias", None) is not None:
            item.bias.assign(generator.uniform(-0.6, 0.6, item.bias.shape).astype("float32"))
        for variable in item.weights:
            # A wrapping quantizer learns its integer bits by tracing; set them here.
            owner, name = variable.path.split("/")[-2:]
            if owner.endswith(("iq", "oq")) and name == "i" and not np.all(np.isfinite(np.asarray(variable))):
                variable.assign(np.full(variable.shape, 3.0, "float32"))
            if spread and name == "f" and int(np.prod(variable.shape)) > 1:
                variable.assign(generator.integers(3, 7, variable.shape).astype("float32"))
    return model


def verified_project(model, path, **optimization):
    project = convert(model, path, {"HLS": KU5P, **VERIFIED, "Optimization": optimization})
    verification = project.manifest["verification"]
    assert verification["transformation_equivalence"] == "passed"
    assert verification["source_conversion_consistency"] == "passed"
    assert verification["model_fidelity_report"]["max_abs_score_diff"] == 0.0
    return project


@pytest.mark.parametrize("name, settings", [
    ("saturating", lambda: {
        "inputs": quantizer("datalane", overflow="SAT"), "weights": quantizer("weight", form="kbi"),
        "biases": quantizer("bias", overflow="WRAP", integer=1),
        "outputs": {"score": quantizer("datalane", overflow="SAT", integer=5, fraction=4)}}),
    ("wrapping", lambda: {
        "inputs": quantizer("datalane", overflow="WRAP", rounding="TRN"),
        "weights": quantizer("weight", per_element=True), "spread": True,
        "outputs": {"hidden_0": quantizer("datalane", overflow="SAT", integer=4, fraction=4)}}),
    ("convergent", lambda: {
        "inputs": quantizer("datalane", rounding="RND_CONV"), "weights": quantizer("weight", overflow="SAT", rounding="TRN"),
        "biases": quantizer("bias", fraction=13), "hidden": (),
        "outputs": {"score": quantizer("datalane", overflow="WRAP", rounding="TRN", integer=5, fraction=4)}}),
], ids=lambda value: value if isinstance(value, str) else "")
def test_quantizer_forms_of_the_model_class_convert_bit_exactly(tmp_path, name, settings):
    project = verified_project(make_model(**settings()), tmp_path / name)

    stages = [stage["strategy"]["id"] for stage in project.manifest["resolved_design"]["stages"]]
    assert stages[:3] == ["phara", "aria-affine-window", "aria-affine-window"]
    assert project.manifest["verification"]["stage_boundaries"]["status"] == "passed"


@pytest.mark.parametrize("name, settings", [
    ("output_quantizer", lambda: {"outputs": {"conv_0": quantizer("datalane", integer=3, fraction=3)}}),
    ("fine_bias", lambda: {"biases": quantizer("bias", fraction=14)}),
    ("unsigned_input", lambda: {"first": quantizer("datalane", overflow="SAT", signed=False)}),
], ids=lambda value: value if isinstance(value, str) else "")
def test_the_fused_first_stage_follows_the_types_of_its_own_operations(tmp_path, name, settings):
    project = verified_project(make_model(blocks=1, hidden=(), **settings()), tmp_path / name)

    assert project.manifest["resolved_design"]["strategy"]["id"] == "phara"


def test_the_types_of_the_first_stage_do_not_limit_a_chain(tmp_path):
    model = make_model(first=quantizer("datalane", overflow="SAT", signed=False),
                       outputs={"conv_0": quantizer("datalane", overflow="SAT", integer=3, fraction=3)})

    project = verified_project(model, tmp_path / "chain")

    assert project.manifest["verification"]["stage_boundaries"]["status"] == "passed"


@pytest.mark.parametrize("settings, code, layer", [
    (lambda: {"inputs": quantizer("datalane", per_element=True), "first": quantizer("datalane"), "spread": True},
     "frontend.numeric.per_element_quantizer", "conv_1"),
    (lambda: {"outputs": {"conv_1": quantizer("datalane", integer=2, fraction=7)}},
     "frontend.numeric.consecutive_quantizers", "conv_1"),
], ids=["per_element", "consecutive"])
def test_quantizer_forms_the_compiler_cannot_express_are_reported_with_their_layer(settings, code, layer):
    with pytest.raises(CompatibilityError) as raised:
        analyze(make_model(**settings()), {"HLS": KU5P})

    findings = [(finding["code"], finding["source_layer"]) for finding in raised.value.findings]
    assert findings[0] == (code, layer)


@pytest.mark.parametrize("integer, fraction", [(3, 5), (2, 2)], ids=["same_type", "contained_type"])
def test_a_second_quantizer_that_changes_no_value_is_accepted(tmp_path, integer, fraction):
    model = make_model(hidden=(), outputs={"conv_1": quantizer("datalane", integer=integer, fraction=fraction)})

    verified_project(model, tmp_path / "consecutive")


def test_a_scaled_quantizer_is_reported_with_its_layer():
    from hgq.config import QuantizerConfig

    scaled = QuantizerConfig("kif", "datalane", scaler=2.0, homogeneous_axis=None, heterogeneous_axis=())
    with pytest.raises(CompatibilityError) as raised:
        analyze(make_model(blocks=1, hidden=(), first=scaled), {"HLS": KU5P})

    assert [(finding["code"], finding["source_layer"]) for finding in raised.value.findings] == [
        ("frontend.numeric.unsupported_quantizer", "conv_0")]
