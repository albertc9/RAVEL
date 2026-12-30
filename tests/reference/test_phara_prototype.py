from copy import deepcopy
from pathlib import Path

import numpy as np

from ravel_hls import convert, refresh
from ravel_hls.analysis.model import _analyze_model
from ravel_hls.compatibility.legacy_design import _rendering_contract
from ravel_hls.frontend.extraction import _native_rendering_contract
from ravel_hls.analysis.phara import (
    DIGIT_SHARING, WHOLE_PRODUCT_SHARING, SharingPolicy, analyze_da_parameters, analyze_hybrid_parameters,
)
from ravel_hls.compatibility.dependencies import inspect_dependencies
from ravel_hls.profiles.aria.plan import build_implementation_plan
from ravel_hls.rendering.vitis import render_aria_project
from ravel_hls.verification.equivalence import (
    predict_baseline,
    predict_optimized,
    require_bit_exact,
)


REFERENCE_MODEL = (
    Path(__file__).parents[2]
    / "references"
    / "cnn_for_arianna"
    / "models"
    / "cnn_for_arianna.keras"
)


def test_phara_p4_direct_fused_cpp_is_bit_exact(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    analyzed = _analyze_model(
        REFERENCE_MODEL,
        {
            "HLS": {"Backend": "Vitis", "IOType": "io_stream"},
            "Optimization": {"TemporalPacking": 4, "DenseParallelism": 2},
        },
    )
    report = analyzed.analysis.to_dict()
    project_path = tmp_path / "phara_p4_direct"
    analyzed.graph.config.config["OutputDir"] = str(project_path)
    analyzed.graph.write()
    compiler = inspect_dependencies()["compiler"]["command"]
    inputs = np.zeros((3, 256, 4), dtype=np.float32)
    inputs[1].fill(1.0)
    inputs[2] = np.random.default_rng(7).integers(
        -32, 33, size=(256, 4)
    ).astype(np.float32) / 32.0
    baseline = predict_baseline(analyzed.graph, inputs, compiler)

    resolved_design = deepcopy(report["resolved_design"])
    resolved_design["implementation_plan"] = build_implementation_plan(
        {"TemporalPacking": 4, "DenseParallelism": 4},
        report["model_facts"],
    )
    resolved_design["specialization"]["dense_parallelism"] = 4
    render_aria_project(
        project_path,
        analyzed.graph.config.config["ProjectName"],
        resolved_design,
        analyzed.parameter_payload,
    )

    top_source = (project_path / "firmware" / "ravel_analysis.cpp").read_text(
        encoding="utf-8"
    )
    assert "phara_pool_aligned_direct_p4_cl" in top_source
    optimized = predict_optimized(project_path, inputs, compiler)
    require_bit_exact(baseline, optimized)


def test_phara_p8_direct_credit_scheduled_cpp_is_bit_exact(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    analyzed = _analyze_model(
        REFERENCE_MODEL,
        {
            "HLS": {"Backend": "Vitis", "IOType": "io_stream"},
            "Optimization": {"TemporalPacking": 4, "DenseParallelism": 2},
        },
    )
    report = analyzed.analysis.to_dict()
    project_path = tmp_path / "phara_p8_direct"
    analyzed.graph.config.config["OutputDir"] = str(project_path)
    analyzed.graph.write()
    compiler = inspect_dependencies()["compiler"]["command"]
    inputs = np.zeros((3, 256, 4), dtype=np.float32)
    inputs[1].fill(1.0)
    inputs[2] = np.random.default_rng(11).integers(
        -32, 33, size=(256, 4)
    ).astype(np.float32) / 32.0
    baseline = predict_baseline(analyzed.graph, inputs, compiler)

    plan = build_implementation_plan(
        {"TemporalPacking": 8, "DenseParallelism": 4},
        report["model_facts"],
    )
    plan["phara"]["realization"] = "direct"
    resolved_design = deepcopy(report["resolved_design"])
    resolved_design["implementation_plan"] = plan
    resolved_design["specialization"] = {
        "temporal_packing": 8,
        "dense_parallelism": 4,
    }
    resolved_design["rendering"] = _rendering_contract(
        _native_rendering_contract(list(analyzed.graph.get_layers())), plan
    )
    render_aria_project(
        project_path,
        analyzed.graph.config.config["ProjectName"],
        resolved_design,
        analyzed.parameter_payload,
    )

    top_source = (project_path / "firmware" / "ravel_analysis.cpp").read_text(
        encoding="utf-8"
    )
    assert "phara_pool_aligned_direct_p8_cl" in top_source
    optimized = predict_optimized(project_path, inputs, compiler)
    require_bit_exact(baseline, optimized)


def test_phara_p8_da_affine_graph_cpp_is_bit_exact(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    analyzed = _analyze_model(
        REFERENCE_MODEL,
        {
            "HLS": {"Backend": "Vitis", "IOType": "io_stream"},
            "Optimization": {"TemporalPacking": 4, "DenseParallelism": 2},
        },
    )
    report = analyzed.analysis.to_dict()
    project_path = tmp_path / "phara_p8_da"
    analyzed.graph.config.config["OutputDir"] = str(project_path)
    analyzed.graph.write()
    compiler = inspect_dependencies()["compiler"]["command"]
    inputs = np.zeros((3, 256, 4), dtype=np.float32)
    inputs[1].fill(1.0)
    inputs[2] = np.random.default_rng(17).integers(
        -32, 33, size=(256, 4)
    ).astype(np.float32) / 32.0
    baseline = predict_baseline(analyzed.graph, inputs, compiler)

    plan = build_implementation_plan(
        {"TemporalPacking": 8, "DenseParallelism": 4},
        report["model_facts"],
    )
    plan["phara"]["realization"] = "da"
    resolved_design = deepcopy(report["resolved_design"])
    resolved_design["implementation_plan"] = plan
    resolved_design["coefficient_realization"] = analyze_da_parameters(
        report["model_facts"], analyzed.parameter_payload
    )
    resolved_design["specialization"] = {
        "temporal_packing": 8,
        "dense_parallelism": 4,
    }
    resolved_design["rendering"] = _rendering_contract(
        _native_rendering_contract(list(analyzed.graph.get_layers())), plan
    )
    render_aria_project(
        project_path,
        analyzed.graph.config.config["ProjectName"],
        resolved_design,
        analyzed.parameter_payload,
    )

    top_source = (project_path / "firmware" / "ravel_analysis.cpp").read_text(
        encoding="utf-8"
    )
    assert "phara_pool_aligned_da_p8_cl" in top_source
    optimized = predict_optimized(project_path, inputs, compiler)
    require_bit_exact(baseline, optimized)


def test_phara_p8_hybrid_affine_graph_cpp_is_bit_exact(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    analyzed = _analyze_model(
        REFERENCE_MODEL,
        {
            "HLS": {"Backend": "Vitis", "IOType": "io_stream"},
            "Optimization": {"TemporalPacking": 4, "DenseParallelism": 2},
        },
    )
    report = analyzed.analysis.to_dict()
    project_path = tmp_path / "phara_p8_hybrid"
    analyzed.graph.config.config["OutputDir"] = str(project_path)
    analyzed.graph.write()
    compiler = inspect_dependencies()["compiler"]["command"]
    inputs = np.zeros((3, 256, 4), dtype=np.float32)
    inputs[1].fill(1.0)
    inputs[2] = np.random.default_rng(23).integers(
        -32, 33, size=(256, 4)
    ).astype(np.float32) / 32.0
    baseline = predict_baseline(analyzed.graph, inputs, compiler)

    plan = build_implementation_plan(
        {"TemporalPacking": 8, "DenseParallelism": 4},
        report["model_facts"],
    )
    plan["phara"]["realization"] = "hybrid"
    resolved_design = deepcopy(report["resolved_design"])
    resolved_design["implementation_plan"] = plan
    resolved_design["coefficient_realization"] = analyze_hybrid_parameters(
        report["model_facts"],
        analyzed.parameter_payload,
        sharing=SharingPolicy(DIGIT_SHARING, 16),
    )
    resolved_design["specialization"] = {
        "temporal_packing": 8,
        "dense_parallelism": 4,
    }
    resolved_design["rendering"] = _rendering_contract(
        _native_rendering_contract(list(analyzed.graph.get_layers())), plan
    )
    render_aria_project(
        project_path,
        analyzed.graph.config.config["ProjectName"],
        resolved_design,
        analyzed.parameter_payload,
    )

    top_source = (project_path / "firmware" / "ravel_analysis.cpp").read_text(
        encoding="utf-8"
    )
    affine_source = (
        project_path / "firmware" / "nnet_utils" / "nnet_aria.h"
    ).read_text(encoding="utf-8")
    assert "phara_pool_aligned_hybrid_p8_cl" in top_source
    assert "DATAFLOW disable_start_propagation" not in top_source
    assert "PIPELINE II=1 rewind=false" in affine_source
    assert "op=mul impl=dsp" in affine_source
    optimized = predict_optimized(project_path, inputs, compiler)
    require_bit_exact(baseline, optimized)


def test_a_recorded_phara_graph_keeps_its_sharing_policy_on_refresh(tmp_path: Path, monkeypatch) -> None:
    config = {
        "HLS": {"Part": "xcku5p-ffvb676-2-e", "ClockPeriod": 5},
        "Optimization": {"TemporalPacking": 8, "DenseParallelism": 4},
        "Verification": {"Mode": "disabled"},
    }
    with monkeypatch.context() as earlier:
        earlier.setattr("ravel_hls.planning.design.CURRENT_SHARING", SharingPolicy(WHOLE_PRODUCT_SHARING, 16))
        project = convert(REFERENCE_MODEL, tmp_path / "earlier", config)
    recorded = project.manifest["resolved_design"]["coefficient_realization"]
    assert recorded["policy"]["version"] == 1

    renewed = refresh(project, REFERENCE_MODEL)

    assert renewed.manifest["resolved_design"]["coefficient_realization"] == recorded
    assert renewed.manifest["architecture_envelope_sha256"] == project.manifest["architecture_envelope_sha256"]
