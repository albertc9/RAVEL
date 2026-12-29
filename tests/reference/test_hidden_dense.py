import re

import numpy as np
import pytest

from ravel_hls import analyze, convert

from test_separable_blocks import KU5P, PACKING, conv, make_block_chain


VERIFIED = {"Verification": {"Mode": "required", "Samples": 8}}


def hidden_chain(**arguments):
    return make_block_chain([conv(3, kernel=5, stride=3), conv(4, kernel=5, stride=3)],
                            height=256, width=4, hidden=(8,), **arguments)


def test_a_hidden_dense_layer_is_recognized_as_a_head_with_a_tail():
    report = analyze(hidden_chain(), {"HLS": {}}).to_dict()

    assert report["recognition"]["head"] == "dense_0"
    assert report["recognition"]["tail"] == ["relu_2", "dense_1"]
    assert "parametrizedactivation" not in {operation["kind"] for operation in report["model_facts"]["operations"]}
    assert report["applicability"] == {"status": "applicable", "findings": []}
    stages = report["resolved_design"]["stages"]
    assert [stage["strategy"]["id"] for stage in stages[-2:]] == ["aria-dense-matrix", "hls4ml-head-tail"]
    assert stages[-2]["output"]["shape"] == [8]
    assert stages[-2]["dense"]["steps"] == (stages[-2]["input"]["words"] * stages[-2]["input"]["lanes"]
                                            // stages[-2]["dense"]["mac_lanes"]) * (8 // stages[-2]["dense"]["output_lanes"])


def test_a_hidden_dense_project_converts_bit_exactly_through_every_boundary(tmp_path):
    project = convert(hidden_chain(), tmp_path / "hidden", {"HLS": KU5P, **VERIFIED})

    manifest = project.manifest
    assert manifest["verification"]["transformation_equivalence"] == "passed"
    assert manifest["verification"]["stage_boundaries"]["status"] == "passed"
    observed = {item["tensor_id"] for item in manifest["verification"]["stage_boundaries"]["observations"]}
    assert {"dense_0:out0", "relu_2:out0"} <= observed


def dense_stage(design):
    return next(stage for stage in design["stages"] if stage["strategy"]["id"] == "aria-dense-matrix")


def test_the_outputs_of_a_step_share_multipliers_where_the_device_ports_are_known(tmp_path):
    project = convert(hidden_chain(), tmp_path / "packed", {"HLS": KU5P, **VERIFIED})
    known = dense_stage(project.manifest["resolved_design"])["dense"]
    unknown = dense_stage(analyze(hidden_chain(), {"HLS": {}}).to_dict()["resolved_design"])["dense"]

    assert known["packing"]["products_per_multiplier"] >= 2
    assert known["packing"]["input_codes"][0] == 0  # the inputs follow a ReLU
    assert known["products"] == known["mac_lanes"] * known["output_lanes"] >= 2 * known["multipliers"]
    assert "packing" not in unknown
    assert unknown["products"] == unknown["multipliers"] == unknown["mac_lanes"] * unknown["output_lanes"]
    assert project.manifest["verification"]["transformation_equivalence"] == "passed"
    assert project.manifest["verification"]["stage_boundaries"]["status"] == "passed"


def test_a_multiplier_shared_by_the_types_alone_stays_when_the_parameters_are_refreshed(tmp_path, monkeypatch):
    from ravel_hls import refresh

    # A project recorded before the exact ranges were used.
    with monkeypatch.context() as earlier:
        earlier.setattr("ravel_hls.planning.temporal.dense_operands", lambda *_: None)
        project = convert(hidden_chain(), tmp_path / "shared", {"HLS": KU5P, **VERIFIED})
    recorded = dense_stage(project.manifest["resolved_design"])["dense"]
    assert recorded["packing"]["id"] == "shared-input-multiplier"

    renewed = refresh(project, hidden_chain())

    assert dense_stage(renewed.manifest["resolved_design"])["dense"] == recorded
    assert renewed.manifest["architecture_envelope_sha256"] == project.manifest["architecture_envelope_sha256"]
    assert renewed.manifest["verification"]["stage_boundaries"]["status"] == "passed"


def test_refresh_keeps_the_generation_and_the_recorded_dense_engine_of_a_real_aria180_project(tmp_path):
    from pathlib import Path
    from zipfile import ZipFile

    from ravel_hls import Project, refresh

    path = tmp_path / "aria180_fixture"
    with ZipFile(Path(__file__).parent / "fixtures/aria180_refresh.zip") as archive:
        archive.extractall(path)
    original = Project.open(path)
    assert original.manifest["schema_version"] == 9
    assert original.manifest["profile"]["generation"]["version"] == "1.8.0"
    assert original.status["source_integrity"] == "clean"
    dense = lambda manifest: next(stage["dense"] for stage in manifest["resolved_design"]["stages"]
                                  if stage["strategy"]["id"] == "aria-dense-matrix")
    recorded = dense(original.manifest)
    assert "packing" not in recorded

    renewed = refresh(original, hidden_chain())

    assert renewed.manifest["profile"]["generation"]["version"] == "1.8.0"
    assert dense(renewed.manifest) == recorded
    header = (renewed.path / "firmware/nnet_utils/ravel_dense.h").read_text()
    assert "dense_matrix_stream" in header and "dense_matrix_shared_stream" not in header


def test_refresh_rebuilds_the_same_design_files_of_a_real_aria182_project(tmp_path):
    from pathlib import Path
    from zipfile import ZipFile

    from ravel_hls import Project, refresh

    path = tmp_path / "aria182_fixture"
    with ZipFile(Path(__file__).parent / "fixtures/aria182_refresh.zip") as archive:
        archive.extractall(path)
    original = Project.open(path)
    assert original.manifest["schema_version"] == 10
    assert original.manifest["profile"]["generation"]["version"] == "1.8.2"
    assert original.status["source_integrity"] == "clean"
    assert dense_stage(original.manifest["resolved_design"])["dense"]["packing"]["id"] == "shared-input-multiplier"
    # The headers of the shared template library follow the installed version.
    library = {"ravel_affine.h", "ravel_windows.h"}
    design_files = lambda: {item.relative_to(path).as_posix(): item.read_bytes() for item in (path / "firmware").rglob("*")
                            if item.is_file() and item.suffix != ".so" and item.name not in library}
    recorded = design_files()

    renewed = refresh(original, hidden_chain())

    assert renewed.manifest["profile"]["generation"]["version"] == "1.8.2"
    assert renewed.manifest["resolved_design"]["stages"] == original.manifest["resolved_design"]["stages"]
    assert renewed.manifest["architecture_envelope_sha256"] == original.manifest["architecture_envelope_sha256"]
    rebuilt = design_files()
    assert [name for name in recorded.keys() | rebuilt.keys() if recorded.get(name) != rebuilt.get(name)] == []
    assert renewed.manifest["verification"]["transformation_equivalence"] == "passed"
    assert renewed.manifest["verification"]["stage_boundaries"]["status"] == "passed"


def test_the_output_lanes_of_the_hidden_dense_follow_the_interval_target():
    relaxed = analyze(hidden_chain(), {"HLS": KU5P, "Optimization": {"TargetII": 400}}).to_dict()["resolved_design"]
    fastest = analyze(hidden_chain(), {"HLS": KU5P}).to_dict()["resolved_design"]

    dense = lambda design: next(stage["dense"] for stage in design["stages"] if stage["strategy"]["id"] == "aria-dense-matrix")
    assert dense(relaxed)["output_lanes"] <= dense(fastest)["output_lanes"]
    assert dense(relaxed)["multipliers"] <= dense(fastest)["multipliers"]


def test_a_single_block_with_a_hidden_dense_layer_converts_through_the_composed_path(tmp_path):
    model = make_block_chain([conv(3, kernel=5, stride=3)], height=64, width=4, hidden=(6,))

    project = convert(model, tmp_path / "single_hidden", {"HLS": {}, **VERIFIED})

    assert project.manifest["resolved_design"]["strategy"]["id"] == "aria-composed"
    assert project.manifest["verification"]["stage_boundaries"]["status"] == "passed"


def test_a_hidden_dense_head_works_with_two_row_packing(tmp_path):
    model = make_block_chain([conv(3), conv(4)], height=64, width=2, hidden=(5,))

    project = convert(model, tmp_path / "hidden_p2", {**PACKING, **VERIFIED})

    assert project.manifest["verification"]["transformation_equivalence"] == "passed"


def test_two_hidden_dense_layers_are_recognized_but_outside_the_support_domain():
    model = make_block_chain([conv(3), conv(4)], height=64, width=2, hidden=(6, 4))

    report = analyze(model, PACKING).to_dict()

    assert report["recognition"]["tail"] == ["relu_2", "dense_1", "relu_3", "dense_2"]
    assert report["applicability"]["status"] == "unsupported"
    assert {item["code"] for item in report["applicability"]["findings"]} == {"family.support.head_form"}


def dense_widths(input_fraction, weight_fraction):
    """A hidden Dense with inputs of 3 and weights of 1 bit plus the given fractions."""
    from test_model_class import make_model, quantizer

    return make_model(first=quantizer("datalane"), inputs=quantizer("datalane", integer=2, fraction=input_fraction),
                      weights=quantizer("weight", fraction=weight_fraction), hidden=(8,))


def narrow_chain():
    # Four-bit inputs and three-bit weights, as in the narrow fine-tuned model.
    return dense_widths(1, 2)


def test_narrow_products_use_logic_when_the_multipliers_are_limited(tmp_path):
    limited = {"HLS": KU5P, "Optimization": {"ResourceLimits": {"DSP": 130}}, **VERIFIED}

    project = convert(narrow_chain(), tmp_path / "logic", limited)

    dense = dense_stage(project.manifest["resolved_design"])["dense"]
    assert dense["multipliers"] == 0 and "packing" not in dense
    assert dense["logic"]["weight_bits"] <= 3 and dense["logic"]["input_codes"] == [0, 7]
    # Vendor reports are read by function name, so the binding has to name the generated function.
    binding = next(item for item in project.manifest["resolved_design"]["report_bindings"] if item["stage_id"] == "dense_0")
    header = (project.path / "firmware/nnet_utils/ravel_dense.h").read_text()
    assert re.findall(r"void (\w+)\(", header) == [binding["functions"][0]["name"]]
    assert project.manifest["verification"]["transformation_equivalence"] == "passed"
    assert project.manifest["verification"]["stage_boundaries"]["status"] == "passed"


def packed_project(model, path, **settings):
    return convert(model, path, {"HLS": KU5P, "Optimization": {"TargetII": 40}, **settings})


def hidden_kernel(model):
    return next(layer.kernel for layer in model.layers if layer.name == "hidden_0")


def test_a_recorded_packing_accepts_refreshed_weights_inside_its_ranges(tmp_path):
    from ravel_hls import refresh

    model = narrow_chain()
    kernel = hidden_kernel(model)
    kernel.assign((np.random.default_rng(7).integers(-3, 4, size=kernel.shape) / 4).astype("float32"))
    project = packed_project(model, tmp_path / "packed_refresh", **VERIFIED)
    assert dense_stage(project.manifest["resolved_design"])["dense"]["packing"]["id"] == "exact-range-fields"
    # Moving whole input groups keeps the values that meet in one multiplier.
    kernel.assign(np.roll(kernel.numpy(), 16, axis=0))

    renewed = refresh(project, model)

    assert dense_stage(renewed.manifest["resolved_design"]) == dense_stage(project.manifest["resolved_design"])
    assert renewed.manifest["verification"]["stage_boundaries"]["status"] == "passed"


def test_refreshed_weights_outside_the_recorded_ranges_need_a_new_conversion(tmp_path):
    from ravel_hls import refresh
    from ravel_hls.exceptions import CompatibilityError

    model = narrow_chain()
    kernel = hidden_kernel(model)
    ordered = np.sort(np.random.default_rng(7).integers(-3, 4, size=kernel.shape) / 4, axis=0).astype("float32")
    balanced = np.empty_like(ordered)
    balanced[0::2], balanced[1::2] = ordered[:len(ordered) // 2], ordered[:len(ordered) // 2 - 1:-1]
    kernel.assign(balanced)
    project = packed_project(model, tmp_path / "balanced", Verification={"Mode": "disabled"})
    # The same weights in another order, now with the largest values side by side.
    kernel.assign(ordered)

    with pytest.raises(CompatibilityError, match="ranges its multipliers were built for"):
        refresh(project, model)
