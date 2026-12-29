"""Shapes, widths and targets outside the measured range of the cost profiles."""

import logging

import pytest

from ravel_hls import analyze, convert

from test_separable_blocks import KU5P, conv, make_block_chain


ENGINES = ["phara", "aria-affine-window", "aria-affine-window"]


def chain(*, first=3, kernel=5, stride=2, last=4, input_bits=None, height=128, width=4, hidden=()):
    """A pooled block and a separable group, inside the measured range by default."""
    return make_block_chain([
        conv(first, kernel=5, stride=3),
        conv(first, kernel=kernel, stride=stride, relu=False, pool=False, diagonal=True),
        conv(last, kernel=1, stride=1, input_bits=input_bits),
    ], height=height, width=width, hidden=hidden)


def design_of(model, *, hls=KU5P, **optimization):
    report = analyze(model, {"HLS": hls, "Optimization": optimization}).to_dict()
    assert report["applicability"] == {"status": "applicable", "findings": []}
    return report["resolved_design"]


def strategies(design):
    return [stage["strategy"]["id"] for stage in design["stages"][:3]]


def outside(design):
    """The facts outside the measured range, by convolution."""
    return {stage["operation_ids"][0]: {item["fact"]: item["value"] for item in stage["estimate"]["outside_measured_range"]}
            for stage in design["stages"] if "outside_measured_range" in stage["estimate"]}


def codes(design):
    return [warning["code"] for warning in design["warnings"]]


@pytest.mark.parametrize("settings, facts", [
    ({"first": 16}, {"conv2d_1": {"channels": 16}, "conv2d_2": {"channels": 16}}),
    ({"last": 24}, {"conv2d_2": {"filters": 24}}),
    ({"kernel": 9}, {"conv2d_1": {"kernel_rows": 9}}),
    ({"stride": 4}, {"conv2d_1": {"stride_rows": 4}}),
    ({"input_bits": 13}, {"conv2d_2": {"input_bits": 13}}),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else "")
def test_a_shape_outside_the_measured_range_keeps_the_specialized_stages(settings, facts):
    design = design_of(chain(height=256, **settings))

    assert strategies(design) == ENGINES
    assert outside(design) == facts
    assert {stage["operation_ids"][0] for stage in design["stages"]
            if stage["estimate"]["confidence"] == "extrapolated"} == set(facts)
    search = design["optimization_search"]
    assert search["selection_reason"] == "extrapolated-predicted-frame-interval"
    assert search["optimality"] == "not-claimed"
    assert "estimate.extrapolated" in codes(design)


def test_a_wider_input_keeps_the_specialized_stages():
    design = design_of(chain(width=8))

    assert strategies(design) == ENGINES
    assert {facts["width"] for facts in outside(design).values()} == {8}


@pytest.mark.parametrize("hls, fact", [
    ({**KU5P, "Part": "xcku5p-ffvb676-3-e"}, {"part": "xcku5p-ffvb676-3-e"}),
    ({**KU5P, "ClockPeriod": 5.128}, {"clock_period_ns": 5.128}),
    ({**KU5P, "ClockPeriod": 4}, {"clock_period_ns": 4}),
], ids=["speed_grade", "slower_clock", "faster_clock"])
def test_another_target_keeps_the_specialized_stages(hls, fact):
    design = design_of(chain(), hls=hls)

    assert strategies(design) == ENGINES
    assert outside(design) == {operation: fact for operation in ("conv2d_0", "conv2d_1", "conv2d_2")}


def test_a_model_inside_the_measured_range_has_no_extrapolated_stage():
    design = design_of(chain())

    assert strategies(design) == ENGINES
    assert outside(design) == {}
    assert design["optimization_search"]["selection_reason"] == "calibrated-predicted-frame-interval"
    assert design["optimization_search"]["optimality"] == "within-enumerated-calibrated-domain"
    assert codes(design) == ["estimate.uncalibrated_native"]


@pytest.mark.parametrize("hls", [{}, {"Part": KU5P["Part"]}, {"ClockPeriod": 5}], ids=["none", "part", "clock"])
def test_nothing_is_extrapolated_without_a_complete_target(hls):
    design = design_of(chain(last=24), hls=hls)

    assert strategies(design) == ["phara", "hls4ml-temporal-block", "hls4ml-temporal-block"]
    assert design["optimization_search"]["selection_reason"] == "retain-incumbent-without-calibrated-coverage"


@pytest.mark.parametrize("target, status, reason", [
    (100, "extrapolated-met", "lowest-lut-within-ii-target"),
    (10, "extrapolated-unmet", "best-effort-ii-target-unmet"),
])
def test_an_interval_target_says_that_its_prediction_is_extrapolated(target, status, reason):
    design = design_of(chain(last=24), TargetII=target)

    assert design["optimization_search"]["target"] == {"ii_cycles": target, "status": status}
    assert design["optimization_search"]["selection_reason"] == reason


def test_measured_plans_come_first_unless_only_an_extrapolated_one_meets_the_target():
    # Two antennas are measured for the window engine and not for shared arithmetic.
    model = make_block_chain([conv(12), conv(4, kernel=5)], height=128, width=2)

    def selected(**optimization):
        return design_of(model, TemporalPacking=2, DenseParallelism=1, **optimization)

    free = selected()
    fastest = {}
    for entry in free["optimization_search"]["candidates"]:
        if entry["selectable"]:
            fastest[entry["confidence"]] = min(entry["predicted_frame_cycles"], fastest.get(entry["confidence"], 10**6))
    assert fastest["extrapolated"] < fastest["calibrated"]
    met, tight = selected(TargetII=fastest["calibrated"]), selected(TargetII=fastest["extrapolated"])

    assert outside(free) == outside(met) == {}
    assert met["optimization_search"]["target"]["status"] == "predicted-met"
    assert tight["optimization_search"]["target"]["status"] == "extrapolated-met"
    assert outside(tight) == {"conv2d_1": {"width": 2}}


def test_planner_choices_are_never_extrapolated():
    search = design_of(chain(last=24))["optimization_search"]

    # One position engine for four positions, and a word of one position, were not measured.
    unmeasured = [entry for entry in search["candidates"]
                  if (entry["arithmetic_schedule"] or {}).get("reuse_factor") == 4
                  or entry["arithmetic_schedule"] and entry["arithmetic_schedule"]["position_lanes"] < 4]
    assert unmeasured
    assert all(not entry["selectable"] and "cost.outside_calibrated_coverage" in entry["rejection_reasons"]
               for entry in unmeasured)


def test_resource_limits_apply_to_every_speed_grade_of_a_device():
    fast = {**KU5P, "Part": "xcku5p-ffvb676-3-e"}

    design = design_of(chain(), hls=fast)
    constraints = design["optimization_search"]["constraints"]
    limited = design_of(chain(), hls=fast, ResourceLimits={"DSP": 150})

    assert constraints["limits_source"] == "device-capacity"
    assert constraints["resource_limits"]["DSP"] == 1824
    selected = next(item for item in limited["optimization_search"]["candidates"]
                    if item["id"] == limited["optimization_search"]["selected_candidate"])
    assert selected["resources"]["values"]["DSP"] <= 150


def test_a_large_kernel_with_few_weights_is_analyzed():
    # 9 x 16 x 16 positions, of which the block-diagonal kernel uses 9 x 16.
    design = design_of(chain(first=16, kernel=9, height=256))

    assert strategies(design) == ENGINES


def test_native_convolutions_are_explained_when_the_target_is_known(caplog, tmp_path):
    across = make_block_chain([conv(3), conv(3, kernel=1, stride=1, pool=False, across=2), conv(4)], height=128, width=2)

    with caplog.at_level(logging.WARNING, logger="ravel_hls"):
        project = convert(across, tmp_path / "across", {
            "HLS": KU5P, "Optimization": {"TemporalPacking": 2, "DenseParallelism": 1},
            "Verification": {"Mode": "disabled"}})

    warnings = project.manifest["resolved_design"]["warnings"]
    native = next(item for item in warnings if item["code"] == "plan.native_convolution")
    assert native["operation_ids"] == ["conv2d_1", "conv2d_2"]
    assert [record.message for record in caplog.records if record.name.startswith("ravel_hls")] == [native["message"]]


@pytest.mark.parametrize("name, settings", [
    ("wide_layers", {"first": 16, "last": 24, "input_bits": 13, "kernel": 9, "height": 256, "hidden": (8,)}),
    ("eight_antennas", {"width": 8, "stride": 4, "height": 256}),
])
def test_extrapolated_plans_convert_bit_exactly_and_say_so_once(tmp_path, caplog, name, settings):
    with caplog.at_level(logging.WARNING, logger="ravel_hls"):
        project = convert(chain(**settings), tmp_path / name, {
            "HLS": KU5P, "Verification": {"Mode": "required", "Samples": 8}})

    design = project.manifest["resolved_design"]
    assert strategies(design) == ENGINES
    assert outside(design)
    assert project.manifest["verification"]["transformation_equivalence"] == "passed"
    assert project.manifest["verification"]["source_conversion_consistency"] == "passed"
    assert project.manifest["verification"]["stage_boundaries"]["status"] == "passed"
    extrapolated = next(item for item in design["warnings"] if item["code"] == "estimate.extrapolated")
    assert [record.message for record in caplog.records if record.name.startswith("ravel_hls")] == [extrapolated["message"]]


def test_an_extrapolated_project_refreshes_without_a_new_selection(tmp_path, caplog):
    from ravel_hls import refresh

    model = chain(last=24)
    project = convert(model, tmp_path / "refresh", {"HLS": KU5P, "Verification": {"Mode": "auto", "Samples": 8}})
    assert outside(project.manifest["resolved_design"])
    caplog.clear()

    renewed = refresh(project, model)

    assert renewed.manifest["resolved_design"]["stages"] == project.manifest["resolved_design"]["stages"]
    assert renewed.manifest["resolved_design"]["warnings"] == project.manifest["resolved_design"]["warnings"]
    assert not [record for record in caplog.records if record.name.startswith("ravel_hls")]
