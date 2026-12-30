"""Source-bound evidence for digit sharing, packed Dense products, finished values and interleaved engines."""

import hashlib
import json
from pathlib import Path

import pytest

from ravel_hls import analyze
from ravel_hls.analysis.dense_products import synthesis_binds
from ravel_hls.analysis.ranges import CodeRange

REPOSITORY = Path(__file__).parents[2]
ROOT = REPOSITORY / "references/qualification/aria_area_optimizations"
MODEL_17 = REPOSITORY / "models/11-18-26/17_k7s2_depthwise_dense32/run_17_k7s2_depthwise_dense32.keras"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def final():
    return {item["project"]: item for item in read("final.json")}


def test_projects_bind_their_frozen_files_and_pass_every_recorded_layer():
    for item in final().values():
        for filename, expected in item["files"].items():
            assert hashlib.sha256((ROOT / item["project"] / filename).read_bytes()).hexdigest() == expected
        assert item["c_verification"] == item["stage_boundaries"] == item["rtl_cosimulation"] == "passed"
        assert item["rtl_protocol"]["status"] == "passed" and item["rtl_protocol"]["output_stall_cycles"] > 0
        assert item["ooc"]["timing"]["wns_ns"] >= 0 and item["ooc"]["timing"]["tns_ns"] == 0
        assert item["ii"] <= item["target_ii"]


def test_the_optimized_cores_keep_the_interval_with_a_third_less_lut():
    earlier = json.loads((REPOSITORY / "references/qualification/aria_1_8_0_separable/final.json").read_text())
    wide = next(item for item in earlier if item["project"] == "final4_m17_t90")
    projects = final()

    for before, after in ((wide, projects["area2_m17_t90"]), (projects["cmp_narrow_dsp"], projects["area2_n01_t90"])):
        assert after["ii"] == before["ii"] and after["latency"] < before["latency"]
        assert after["ooc"]["resources"]["LUT"] < 0.67 * before["ooc"]["resources"]["LUT"]


def test_every_dense_stage_was_built_with_its_planned_multipliers():
    for project in ("area2_m17_t90", "area2_n01_t90"):
        dense = next(stage for stage in final()[project]["stages"] if "dense" in stage)
        assert dense["multipliers"]["planned"] == dense["multipliers"]["synthesized"] == dense["dense"]["multipliers"]


def test_the_binding_rule_agrees_with_every_measured_packing():
    measurements = read("dense_binding.json")["measurements"]

    assert len(measurements) >= 100
    for item in measurements:
        bits = item["input_codes_bits"]
        values = CodeRange(-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if item["input_signed"] else CodeRange(0, (1 << bits) - 1)
        assert synthesis_binds(values, item["weight_bits"], item["summed_lanes"]) == (item["planned"] == item["built"])


@pytest.fixture(scope="module")
def predicted():
    if not MODEL_17.exists():
        pytest.skip("the trained models are part of the repository, not of the source package")
    report = analyze(MODEL_17, {"HLS": {"Part": "xcku5p-ffvb676-2-e", "ClockPeriod": 5}, "Optimization": {"TargetII": 90}}).to_dict()
    search = report["resolved_design"]["optimization_search"]
    return next(item for item in search["candidates"] if item["id"] == search["selected_candidate"])["resources"]["values"]


def test_the_resource_prediction_covers_the_routed_core(predicted):
    routed = final()["area2_m17_t90"]["ooc"]["resources"]

    assert routed["LUT"] <= predicted["LUT"] <= 1.5 * routed["LUT"]
    assert routed["DSP"] <= predicted["DSP"] and routed["FF"] <= predicted["FF"]
    # The estimate counts 18-Kib blocks, two to a tile.
    assert 2 * routed["BRAM_TILES"] <= predicted["BRAM"] <= 2 * 2 * routed["BRAM_TILES"]
