"""Position engines that finish a window in the rows a stride leaves idle."""

import pytest

from ravel_hls import analyze, convert, refresh

from test_model_class import KU5P, VERIFIED
from test_separable_blocks import conv, make_block_chain


def middle_stage(report):
    return next(stage for stage in report["resolved_design"]["stages"] if "conv2d_1" in stage["operation_ids"])


def schedules(report):
    return [entry["arithmetic_schedule"] for entry in report["optimization_search"]["candidates"]
            if entry["arithmetic_schedule"]]


def only(monkeypatch, wanted):
    """Offer one arithmetic schedule of each stage to the search, so that the test reaches its lowering."""
    from ravel_hls.planning import calibration, strategies

    every = strategies.arithmetic_schedules
    monkeypatch.setattr(strategies, "arithmetic_schedules", lambda window: tuple(
        item for item in every(window) if wanted(item, window)) or every(window)[:1])
    monkeypatch.setattr(calibration.ConstantMatrixCostProfile, "measured_choice", lambda *arguments: True)
    monkeypatch.setattr(calibration.WindowCostProfile, "measured_choice", lambda *arguments: False)


@pytest.mark.parametrize("name,blocks,height,width,reuse,closing", [
    # The rows after the last window: one, none, two of a stride of three.
    ("row_after", [conv(3), conv(4, kernel=4, stride=2, pool=False), conv(4, kernel=1, stride=1)], 128, 4, 2, 0),
    ("closing_row", [conv(3), conv(4, kernel=3, stride=2, pool=False), conv(4, kernel=1, stride=1)], 128, 4, 2, 1),
    ("stride_three", [conv(3), conv(4, kernel=3, stride=3)], 128, 4, 2, 0),
    ("every_engine_shared", [conv(3), conv(4, kernel=2, stride=5, pool=False), conv(3, kernel=1, stride=1)], 128, 4, 4, None),
    ("one_row_kernel", [conv(3), conv(4, kernel=1, stride=2, pool=False), conv(3, kernel=1, stride=1)], 128, 4, 2, None),
    ("two_words_per_row", [conv(3), conv(4, kernel=3, stride=2)], 128, 8, 2, None),
])
def test_an_interleaved_convolution_writes_the_same_codes(tmp_path, monkeypatch, name, blocks, height, width, reuse, closing):
    only(monkeypatch, lambda item, window: item.to_dict()["id"] == "interleaved-position-engines"
         and item.reuse_factor == reuse and window.positions == 4)

    manifest = convert(make_block_chain(blocks, height=height, width=width), tmp_path / name, {
        "HLS": KU5P, "Optimization": {"TemporalPacking": 2, "DenseParallelism": 1}, **VERIFIED}).manifest

    stage = middle_stage(manifest)
    assert stage["arithmetic_schedule"]["id"] == "interleaved-position-engines"
    assert stage["arithmetic_schedule"]["reuse_factor"] == reuse
    assert closing in (None, stage["arithmetic_schedule"]["closing_rows"])
    functions = next(item for item in manifest["resolved_design"]["report_bindings"] if item["stage_id"] == "conv2d_1")["functions"]
    assert functions[0]["name"] == "interleaved_conv"
    assert manifest["verification"]["stage_boundaries"]["status"] == "passed"


def test_idle_rows_halve_the_engines_of_a_strided_convolution_without_more_cycles(tmp_path):
    model = make_block_chain([conv(4), conv(4, kernel=4, stride=2, pool=False), conv(4, kernel=1, stride=1)], height=128, width=4)
    config = {"HLS": KU5P, "Optimization": {"TargetII": 200}, **VERIFIED}

    project = convert(model, tmp_path / "idle", config)

    stage = middle_stage(project.manifest)
    assert stage["arithmetic_schedule"] == {
        "id": "interleaved-position-engines", "version": 1, "position_lanes": 4, "engines": 2,
        "reuse_factor": 2, "phase_loop_ii": 1, "closing_rows": 0}
    renewed = refresh(project, model)
    assert middle_stage(renewed.manifest) == stage


def test_a_convolution_that_moves_one_row_has_no_idle_rows():
    model = make_block_chain([conv(4), conv(4, kernel=3, stride=1, pool=False), conv(4, kernel=1, stride=1)], height=64, width=4)
    report = analyze(model, {"HLS": KU5P}).to_dict()["resolved_design"]
    assert schedules(report)
    assert {item["id"] for item in schedules(report)} == {"phased-position-engines"}
