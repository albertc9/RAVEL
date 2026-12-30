"""A convolution stage writes the values of the ReLU and the pool that follow it."""

import pytest

from ravel_hls import convert, refresh

from test_model_class import KU5P, VERIFIED, make_model, quantizer, verified_project
from test_separable_blocks import PACKING, conv, make_block_chain


def stage_of(manifest, operation):
    return next(stage for stage in manifest["resolved_design"]["stages"] if operation in stage["operation_ids"])


def observed(manifest):
    assert manifest["verification"]["stage_boundaries"]["status"] == "passed"
    return {item["tensor_id"] for item in manifest["verification"]["stage_boundaries"]["observations"]}


def reported_functions(manifest, operation):
    return [function["name"] for binding in manifest["resolved_design"]["report_bindings"]
            if binding["stage_id"] == operation for function in binding["functions"]]


def test_a_later_pooled_block_compares_finished_values(tmp_path):
    manifest = verified_project(make_model(), tmp_path / "finished").manifest

    stage = stage_of(manifest, "conv2d_2")
    assert stage["finish"]["operations"] == ["relu_1", "max_pool2d_1"]
    assert "max_pool2d_1:out0" in observed(manifest)
    assert not {"conv2d_2:out0", "relu_1:out0"} & observed(manifest)
    assert reported_functions(manifest, "conv2d_2")[1:] == ["finished_pool"]


def test_a_quantizer_that_wraps_stays_behind_the_pool(tmp_path):
    model = make_model(inputs=quantizer("datalane", overflow="WRAP", rounding="TRN"), biases=quantizer("bias", integer=5))
    manifest = verified_project(model, tmp_path / "wrapping").manifest

    assert stage_of(manifest, "conv2d_2")["finish"]["operations"] == ["relu_1"]
    assert {"relu_1:out0", "max_pool2d_1:out0"} <= observed(manifest)
    assert reported_functions(manifest, "conv2d_2")[1:] == ["scheduled_pool"]


@pytest.mark.parametrize("strategy,config", [
    ("aria-window-stream", {"HLS": {"Part": "xcku5p-ffvb676-2-e", "ClockPeriod": 5},
                            "Optimization": {"TemporalPacking": 2, "DenseParallelism": 1}}),
    ("hls4ml-temporal-block", PACKING)])
def test_a_block_without_a_pool_writes_rectified_values(tmp_path, strategy, config):
    model = make_block_chain([conv(3), conv(3, pool=False), conv(4, kernel=1, stride=1)], height=64)
    manifest = convert(model, tmp_path / "unpooled", {**config, **VERIFIED}).manifest

    stage = stage_of(manifest, "conv2d_1")
    if stage["strategy"]["id"] == "hls4ml-temporal-block":
        assert "finish" not in stage
        assert {"conv2d_1:out0", "relu_1:out0"} <= observed(manifest)
    else:
        assert stage["finish"]["operations"] == ["relu_1"]
        assert "relu_1:out0" in observed(manifest) and "conv2d_1:out0" not in observed(manifest)


def test_a_recorded_stage_without_finished_values_keeps_its_separate_operations(tmp_path, monkeypatch):
    model = make_model()
    # A project recorded before a convolution finished its values.
    with monkeypatch.context() as earlier:
        earlier.setattr("ravel_hls.planning.temporal.finished_values", lambda *_: None)
        project = convert(model, tmp_path / "separate", {"HLS": KU5P, **VERIFIED})
    recorded = stage_of(project.manifest, "conv2d_2")
    assert "finish" not in recorded

    renewed = refresh(project, model)

    assert stage_of(renewed.manifest, "conv2d_2") == recorded
    assert {"conv2d_2:out0", "relu_1:out0", "max_pool2d_1:out0"} <= observed(renewed.manifest)
    assert renewed.manifest["architecture_envelope_sha256"] == project.manifest["architecture_envelope_sha256"]
