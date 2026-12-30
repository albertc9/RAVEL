"""A core input type that is fixed by the system instead of learned by the model."""

import numpy as np
import pytest

from ravel_hls import analyze, convert, refresh
from ravel_hls.exceptions import ConfigurationError

from test_model_class import KU5P, VERIFIED, make_model, quantizer


def numeric(width, integer, *, signed=True, rounding="TRN", saturation="WRAP"):
    return {"kind": "fixed", "width": width, "integer": integer, "signed": signed,
            "rounding": rounding, "saturation": saturation, "saturation_bits": 0}


def fixed_input(model, path, precision, *, inputs=None, **optimization):
    project = convert(model, path, {"HLS": {**KU5P, "InputPrecision": precision}, **VERIFIED, "Optimization": optimization},
                      verification_inputs=inputs)
    verification = project.manifest["verification"]
    assert verification["transformation_equivalence"] == "passed"
    # The Keras model applies its own first quantizer to the values of the fixed type.
    assert verification["source_conversion_consistency"] == "passed"
    assert verification["model_fidelity_report"]["max_abs_score_diff"] == 0.0
    return project


def types(project):
    interface = project.manifest["interfaces"]["hls_stream_interface"]
    return interface["input_type"], interface["output_type"]


def test_a_chain_reads_the_fixed_type_and_applies_its_own_first_quantizer(tmp_path):
    # The model learned nine bits with a range of 8; the fixed type covers 16 with finer steps.
    windows = np.random.default_rng(5).normal(0.0, 6.0, (12, 64, 4, 1)).astype("float32")

    project = fixed_input(make_model(), tmp_path / "chain", "ap_fixed<12,5>", inputs=windows)

    manifest = project.manifest
    assert types(project)[0] == numeric(12, 5)
    assert manifest["interfaces"]["rtl_interface"]["expected"]["input_tdata_bits"] == 32 * 16
    assert manifest["interfaces"]["rtl_interface"]["expected"]["input_scalar_bits"] == 12
    conversion = manifest["resolved_design"]["rendering"]["input_conversion"]
    assert conversion["source"] == numeric(12, 5)
    assert conversion["target"] == numeric(9, 4, rounding="RND", saturation="SAT_SYM")
    assert manifest["verification"]["corpora"]["supplied"]["input_numeric_type"] == numeric(12, 5)
    assert manifest["verification"]["stage_boundaries"]["status"] == "passed"
    assert {"stage_id": "input_0", "functions": [{"name": "convert_input"}]} in manifest["resolved_design"]["report_bindings"]
    vectors = (project.path / "tb_data/rtl_input_words.hex").read_text().split()
    assert {len(word) for word in vectors} == {32 * 16 // 4}


@pytest.mark.parametrize("name, first, precision, optimization", [
    ("phara", dict(rounding="RND_CONV", overflow="SAT"), "ap_fixed<14,6>", {}),
    ("two_rows", dict(rounding="TRN", overflow="WRAP"), "ap_fixed<11,5>", {"TemporalPacking": 2, "DenseParallelism": 1}),
    ("unsigned_values", dict(overflow="SAT", signed=False), "ap_fixed<10,5>", {}),
], ids=lambda value: value if isinstance(value, str) and "<" not in value else "")
def test_a_single_block_reads_the_fixed_type(tmp_path, name, first, precision, optimization):
    model = make_model(blocks=1, hidden=(), first=quantizer("datalane", **first))

    project = fixed_input(model, tmp_path / name, precision, **optimization)

    assert "convert_input" in (project.path / f"firmware/{name}.cpp").read_text()


def test_without_the_setting_the_learned_type_stays_and_is_stated_completely(tmp_path):
    project = convert(make_model(blocks=1, hidden=()), tmp_path / "learned", {"HLS": KU5P, "Verification": {"Mode": "disabled"}})

    learned, score = types(project)
    assert learned == numeric(9, 4, rounding="RND", saturation="SAT_SYM")
    assert score["kind"] == "fixed" and score["width"] == project.manifest["interfaces"]["hls_stream_interface"]["output_scalar_bits"]
    assert "input_conversion" not in project.manifest["resolved_design"]["rendering"]
    assert "convert_input" not in (project.path / "firmware/nnet_utils/nnet_aria.h").read_text()
    assert "InputPrecision" not in project.config["HLS"]


@pytest.mark.parametrize("precision, converted", [
    ("ap_fixed<9,4,AP_RND,AP_SAT_SYM>", False),
    # The same bits without the symmetric range include one more code, which the model clips.
    ("ap_fixed<9,4>", True),
])
def test_a_type_with_the_same_codes_needs_no_conversion(precision, converted):
    report = analyze(make_model(), {"HLS": {**KU5P, "InputPrecision": precision}}).to_dict()

    assert ("input_conversion" in report["resolved_design"]["rendering"]) == converted


@pytest.mark.parametrize("precision", ["float", "ap_fixed<10>", "ap_fixed<0,5>", "ap_fixed<40,5>", "ap_fixed<10,5,AP_RND_ZERO>", 10, ""])
def test_an_input_type_that_is_not_a_supported_fixed_point_type_is_rejected(precision):
    with pytest.raises(ConfigurationError, match="HLS.InputPrecision"):
        analyze(make_model(blocks=1, hidden=()), {"HLS": {**KU5P, "InputPrecision": precision}})


def test_refresh_keeps_the_fixed_type(tmp_path):
    model = make_model(blocks=1, hidden=())
    project = fixed_input(model, tmp_path / "refreshed", "ap_fixed<10,5>")
    kernel = next(layer.kernel for layer in model.layers if layer.name == "conv_0")
    kernel.assign(-kernel.numpy())

    renewed = refresh(project, model)

    assert types(renewed)[0] == numeric(10, 5)
    assert renewed.config["HLS"]["InputPrecision"] == "ap_fixed<10,5>"
    assert renewed.manifest["architecture_contract_sha256"] == project.manifest["architecture_contract_sha256"]
    assert renewed.manifest["verification"]["transformation_equivalence"] == "passed"
